from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.sparse import csr_matrix

from .codecs import compress_metadata, encode_passages, unit


def _incidence(entities):
    vocabulary = {e: i for i, e in enumerate(sorted(set().union(*entities)))}
    columns, offsets = [], [0]
    for entity_set in entities:
        columns.extend(sorted(vocabulary[e] for e in entity_set))
        offsets.append(len(columns))
    # int32 avoids the overflow possible with uint8 mention intersections.
    return csr_matrix((np.ones(len(columns), dtype=np.int32), columns, offsets),
                      shape=(len(entities), len(vocabulary)), dtype=np.int32)


def distribution(counts,idf):
    weights={k:n*idf[k] for k,n in counts.items()}
    total=math.fsum(weights.values())
    return {k:v/total for k,v in weights.items()} if total else {}


def overlap(a,b):
    if not a or not b:
        return None
    if len(a)>len(b):
        a,b=b,a
    return min(1.,math.fsum(min(v,b.get(k,0.)) for k,v in a.items()))


def validate(original, edges, root, width):
    # Source membership and edge ancestry are independent of live query features.
    masks = []
    for i,children in enumerate(original):
        masks.append((masks[children[0]] | masks[children[1]]) if children else 1 << i)
    parents = Counter()
    for node,children in edges.items():
        if not original[node]:
            if children:
                raise ValueError("Passage cannot acquire children")
            continue
        if not 2 <= len(children) <= width:
            raise ValueError("Unexpected branching factor")
        seen=0
        for child in children:
            if child not in edges or child >= node or seen & masks[child]:
                raise ValueError("Cycle, absent child or overlapping original subtrees")
            parents[child]+=1
            seen |= masks[child]
        if seen != masks[node]:
            raise ValueError("Descendant membership changed")
    if (root not in edges or parents[root] or any(parents[i]!=1 for i in edges if i!=root)
            or {i for i,v in edges.items() if not v} != {i for i,v in enumerate(original) if not v}):
        raise ValueError("Invalid root or leaf coverage")


def members(children):
    rows = []
    for i, kids in enumerate(children):
        rows.append(np.concatenate([rows[k] for k in kids]) if kids else np.array([i]))
    return rows


def hybrid_similarity(vectors, entities, block=128):
    n = len(entities)
    normalized = vectors.astype(np.float64)
    normalized /= np.linalg.norm(normalized, axis=1, keepdims=True)
    incidence = _incidence(entities).astype(np.float64)
    df = np.asarray(incidence.sum(axis=0)).ravel()
    idf = np.log((n + 1) / (df + 1)) + 1
    weighted = incidence.multiply(idf).tocsr()
    sizes = np.asarray(weighted.sum(axis=1)).ravel()
    scores = np.empty(n * (n - 1) // 2)
    for start in range(0, n, block):
        end = min(start + block, n)
        common = (weighted[start:end] @ incidence.T).toarray()
        denom = np.minimum(sizes[start:end, None], sizes[None, :])
        entity = np.clip(np.divide(common, denom, out=np.zeros_like(common), where=denom > 0), 0, 1)
        cosine = normalized[start:end] @ normalized.T
        values = .7 * cosine + (1 - .7) * entity
        for local, i in enumerate(range(start, end)):
            offset = n * i - i * (i + 1) // 2
            scores[offset:offset + n - i - 1] = np.clip(values[local, i + 1:], -1, 1)
    return scores


def hierarchy(vectors, entities):
    n = len(entities)
    if n == 1:
        return ((),)
    merges = linkage(np.maximum(0, 1 - hybrid_similarity(vectors, entities)), method="complete")
    first = list(range(n))
    children = [()] * n
    for left, right, _, _ in merges:
        a, b = sorted((int(left), int(right)), key=first.__getitem__)
        children.append((a, b))
        first.append(first[a])
    return tuple(children)


def contract(children, entities):
    frequency = Counter(k for keys in entities for k in keys)
    idf = {k: math.log((len(entities)+1)/(count+1))+1 for k, count in frequency.items()}
    counts, profiles = [], []
    for j, kids in enumerate(children):
        keys = counts[kids[0]] + counts[kids[1]] if kids else Counter(entities[j])
        counts.append(keys)
        profiles.append(distribution(keys, idf))

    def similarity(a, b):
        return overlap(profiles[min(a,b)], profiles[max(a,b)])

    scores = [similarity(parent, child) for parent, kids in enumerate(children) for child in kids
              if children[child]]
    valid = [s for s in scores if s is not None]
    threshold = float(np.quantile(valid, .45)) if valid else None
    root = len(children)-1
    stack = [root]
    edges = {}
    while stack:
        parent = stack.pop()
        frontier = list(children[parent])
        while len(frontier) < 32 and threshold is not None:
            scores = [(similarity(parent, child), child) for child in frontier if children[child]]
            eligible = [(score, child) for score, child in scores if score is not None and score >= threshold]
            if not eligible:
                break
            _, child = min(eligible, key=lambda row: (-row[0], row[1]))
            offset = frontier.index(child)
            frontier[offset:offset+1] = children[child]
        edges[parent] = tuple(frontier)
        stack.extend(reversed(frontier))
    validate(children, edges, root, 32)
    return tuple(edges.get(i, ()) for i in range(len(children)))


def topic_nodes(children, rows, target):
    frontier = [len(children)-1]
    while len(frontier) < target:
        eligible = [i for i in frontier if children[i]]
        if not eligible:
            break
        i = max(eligible, key=lambda j: (len(rows[j]), -j))
        frontier.remove(i)
        frontier.extend(children[i])
    return np.asarray(frontier, np.int32)


def index_arrays(vectors, passage_ids, entities, kind, *, contiguous=False):
    children = contract(hierarchy(vectors, entities), entities)
    rows = members(children)
    parents = {child: parent for parent, kids in enumerate(children) for child in kids}
    nodes = topic_nodes(children, rows, 256)
    groups = [rows[i] for i in nodes]
    n = len(vectors)
    assert sorted(i for group in groups for i in group) == list(range(n))
    term_rows = defaultdict(list)
    for i, keys in enumerate(entities):
        for key in keys:
            term_rows[key].append(i)
    topic_postings = defaultdict(list)
    for j, group in enumerate(groups):
        counts = Counter(k for p in group for k in entities[p])
        for token, count in counts.items():
            rarity = np.log((n+1)/(len(term_rows[token])+1))
            if rarity > 1:
                topic_postings[token].append((-rarity*count/len(group), j))

    def bytes_json(value):
        return np.frombuffer(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(), np.uint8)

    labels = None
    if kind == "residual4":
        labels = np.empty(n, np.int32)
        for j, i in enumerate(topic_nodes(children, rows, 64)):
            labels[rows[i]] = j
    arrays = encode_passages(vectors, kind, labels)
    arrays.update(
        passage_ids=np.asarray(passage_ids), entity_json=bytes_json(term_rows),
        entity_size=np.array([len(keys) for keys in entities], np.int32),
        entry_vectors=unit(np.stack([vectors[g].mean(axis=0) for g in groups])),
        entry_start=np.r_[0, np.cumsum([len(g) for g in groups])].astype(np.int32),
        entry_members=np.concatenate(groups).astype(np.int32),
        entry_parents=np.array([parents.get(i, -1) for i in nodes], np.int32),
        topic_json=bytes_json({k: [i for _, i in sorted(v)[:24]] for k, v in topic_postings.items()}),
    )
    if contiguous:
        order = arrays["entry_members"]
        inverse = np.empty(n, np.int32)
        inverse[order] = np.arange(n, dtype=np.int32)
        for key, array in arrays.items():
            if key in {"leaf_codes", "leaf_scale", "leaf_norm", "leaf_topics"}:
                arrays[key] = array[order]
        arrays["codec_row"] = inverse
    return compress_metadata(arrays)


def save_index(path, arrays, configuration):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez(stream, **arrays)
    with path.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump({"config": configuration}, stream)

