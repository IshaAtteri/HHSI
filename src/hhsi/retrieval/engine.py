import json
from pathlib import Path

import numpy as np

from ..indexing.codecs import packed_bits_dot, postings

CAPACITIES = (32, 64, 128)


class RetrievalEngine:
    def __init__(self, arrays, config):
        self.a = arrays
        self.cfg = config
        self.pids = arrays["id_bytes"].astype(str) if "id_bytes" in arrays else arrays["passage_ids"]
        self.tie = np.argsort(np.argsort(self.pids, kind="stable"), kind="stable")
        self.n = len(self.pids)
        self.all = np.arange(self.n, dtype=np.int32)
        self.entity = postings(arrays, "entity") if "entity_offsets" in arrays else {
            k: np.asarray(v, np.int32) for k, v in
            json.loads(arrays["entity_json"].tobytes()).items()} if "entity_json" in arrays else {}
        self.topic_entity = postings(arrays, "topic", lists=True) if "topic_offsets" in arrays else (
            json.loads(arrays["topic_json"].tobytes()) if "topic_json" in arrays else {})

    def route_topics(self, q, keys, k, cost):
        centroids = self.a["entry_vectors"]
        terms = sorted((key for key in keys if key in self.topic_entity),
                       key=lambda key: (len(self.topic_entity[key]), key))[:4]
        votes = np.zeros(len(centroids), np.float32)
        for key in sorted(keys):
            posted = self.topic_entity.get(key, [])
            if posted:
                votes[posted] += 1 / len(posted)**.5
        picks = {i for key in terms for i in self.topic_entity[key][:8]}
        all_scores = centroids[np.arange(len(centroids))] @ q
        picks.update(np.argsort(-all_scores, kind="stable")[:8 if picks else 16])
        ids = np.array(sorted(picks), np.int32)
        values = centroids[ids] @ q
        values += .15 * votes[ids]
        selected = ids[np.lexsort((ids, -values))][:16]
        cost["semantic"] += len(centroids) + len(ids)
        cost["dimensions"] += (len(centroids) + len(ids)) * len(q)
        cost["postings"] = len(keys) * 2
        cost["topics"] = len(selected)
        return selected

    def retrieve(self, q, keys, k):
        if type(k) is not int or k not in CAPACITIES:
            raise ValueError("Capacity must be 32, 64 or 128")
        a, c = self.a, self.cfg
        cost = dict(semantic=0, dimensions=0, entity=0, topics=0, postings=0, projection=0, packed_bytes=0)
        if c["mode"] == "flat":
            rows = self.all
            found = None
        else:
            topics = self.route_topics(q, keys, k, cost)
            start = a["entry_start"]
            blocks = [a["entry_members"][start[j]:start[j+1]] for j in topics]
            rows = np.sort(np.concatenate(blocks)) if blocks else np.empty(0, np.int32)
            found = rows
        if not len(rows):
            return rows, np.empty(0), found, dict(cost, passage=0)
        index = a["codec_row"][rows] if "codec_row" in a else rows
        kind = c["leaf"]
        if kind == "float":
            values = a["leaves"] @ q if found is None else a["leaves"][index] @ q
        elif kind == "int8":
            codes = a["leaf_codes"] if found is None else a["leaf_codes"][index]
            values = np.einsum("ij,j->i", codes, q, dtype=np.float32, optimize=False)
            values *= a["leaf_scale"][index] / a["leaf_norm"][index]
            cost["packed_bytes"] = codes.nbytes
        else:
            codes = a["leaf_codes"] if found is None and len(index) == len(a["leaf_codes"]) else a["leaf_codes"][index]
            cost["packed_bytes"] = len(index) * codes.shape[1]
            values = packed_bits_dot(codes, q) * a["leaf_scale"][index]
            if kind == "residual4":
                values += (a["leaf_centers"] @ q)[a["leaf_topics"][index]]
            values = values / a["leaf_norm"][index]
        semantic_all = c.get("semantic_all") and k == 128
        advanced_score = c.get("einsum_int8") or c.get("semantic_weight")
        if c.get("hybrid"):
            hits = np.zeros(self.n, np.float32)
            for key in sorted(keys):
                if key in self.entity:
                    hits[self.entity[key]] += 1
            h = hits[rows]
            if semantic_all:
                values = .9 * values + .1 * h / np.maximum(1, len(keys) + a["entity_size"][rows] - h)
            elif advanced_score:
                base = h / np.maximum(1, len(keys) + a["entity_size"][rows] - h)
                alpha = c.get("semantic_weight", .7) if k <= 64 else .7
                values = alpha * values + (1-alpha) * ((1-0.) * base + 0. * h / max(1, len(keys)))
            else:
                values = .7 * values + .3 * h / np.maximum(1, len(keys) + a["entity_size"][rows] - h)
            cost["entity"] = len(rows)
        cost["passage"] = len(rows)
        cost["semantic"] += len(rows)
        cost["dimensions"] += len(rows) * len(q)
        if not semantic_all:
            cost["bytes_accessed_lower"] = cost["packed_bytes"] if advanced_score else (
                cost["packed_bytes"] or len(rows) * len(q) * (4 if kind == "float" else 1))
        if not advanced_score and len(rows) > k:
            pivot = np.partition(values, len(values)-k)[len(values)-k]
            keep = values >= pivot
            rows, values = rows[keep], values[keep]
        order = np.lexsort((self.tie[rows], -values))[:k]
        return rows[order], values[order], found, cost


def load_index(path, effective_configuration=None):
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    config = effective_configuration
    if config is None:
        config = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["config"]
    return RetrievalEngine(arrays, config)
