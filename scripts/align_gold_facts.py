from array import array
from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path
from src.hhsi.retrieval.frozen import ROOT
from src.hhsi.retrieval.common import load_passages

CORPUS = ROOT / "data/raw/corpus.json"
DEFAULT_QUESTIONS = ROOT / "data/raw/MultiHopRAG.json"
DEFAULT_PASSAGES = ROOT / "data/processed/multihoprag_passages.jsonl"
PUNCTUATION = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "‐": "-", "‑": "-",
                             "–": "-", "—": "-"})


def normalize_with_offsets(text):
    normalized, starts, ends = [], array("I"), array("I")
    for i, char in enumerate(text):
        if char.isspace():
            if not normalized:
                continue
            if normalized[-1] == " ":
                ends[-1] = i + 1
                continue
            char = " "
        normalized.append(char.translate(PUNCTUATION))
        starts.append(i)
        ends.append(i + 1)
    if normalized and normalized[-1] == " ":
        normalized.pop()
        starts.pop()
        ends.pop()
    return "".join(normalized), starts, ends


def find_spans(haystack, needle):
    """Find every occurrence without matching a prefix or suffix inside a word."""
    if not needle:
        return
    start = haystack.find(needle)
    while start != -1:
        end = start + len(needle)
        left_inside = start > 0 and (haystack[start - 1].isalnum() or haystack[start - 1] == "_")
        right_inside = end < len(haystack) and (haystack[end].isalnum() or haystack[end] == "_")
        if not ((needle[0].isalnum() or needle[0] == "_") and left_inside
                or (needle[-1].isalnum() or needle[-1] == "_") and right_inside):
            yield start, end
        start = haystack.find(needle, start + 1)


def locate(body, fact, normalized_body):
    hits = {pair: "exact" for pair in find_spans(body, fact.strip())}
    normalized, starts, ends = normalized_body
    query, _, _ = normalize_with_offsets(fact)
    for start, end in find_spans(normalized, query):
        hits.setdefault((starts[start], ends[end - 1]), "normalized")
    return [(start, end, hits[start, end]) for start, end in sorted(hits)]


def validate_offsets(article, chunks):
    body = article["body"]
    positions = array("I", (i for i, char in enumerate(body) if not char.isspace()))
    compact = "".join(body[i] for i in positions)
    covered = 0
    for i, chunk in enumerate(chunks):
        start, end = chunk["source_start"], chunk["source_end"]
        if (type(start) is not int or type(end) is not int
                or not 0 <= start <= covered < end <= len(compact)
                or chunk["chunk_id"] != i
                or "".join(chunk["text"].split()) != compact[start:end]
                or any(chunk[field] != article[field] for field in ("url", "title", "source"))):
            raise ValueError(f"Unreliable source offsets or metadata: {chunk['passage_id']}")
        covered = end
    if not covered or covered != len(compact):
        raise ValueError(f"Passages do not cover article {article['url']}")
    return positions


def minimal_covers(intervals, start, end):
    """Return all inclusion-minimal gap-free covers in source order."""
    solutions = set()
    stack = [(start, ())]
    while stack:
        frontier, chosen = stack.pop()
        if frontier >= end:
            # An interior selection is redundant if its neighbors overlap.
            if all(chosen[i - 1][2] < chosen[i + 1][1] for i in range(1, len(chosen) - 1)):
                # The second chunk may already start at the evidence start,
                # or the penultimate chunk may already reach its end.
                if len(chosen) < 2 or (chosen[1][1] > start and chosen[-2][2] < end):
                    solutions.add(tuple(chunk[0] for chunk in chosen))
            continue
        for interval in intervals:
            _, low, high = interval
            if low <= frontier < high:
                stack.append((high, (*chosen, interval)))
    return [list(cover) for cover in sorted(solutions, key=lambda cover: (len(cover), cover))]


def align_fact(article, chunks, positions, normalized, fact):
    occurrences = []
    for start, end, method in locate(article["body"], fact, normalized):
        low, high = bisect_left(positions, start), bisect_left(positions, end)
        overlapping = [(p["passage_id"], p["source_start"], p["source_end"]) for p in chunks
                       if p["source_start"] < high and p["source_end"] > low]
        complete = [pid for pid, left, right in overlapping if left <= low and right >= high]
        combinations = minimal_covers(overlapping, low, high) if not complete else []
        occurrences.append({"article_char_span": [start, end],
                            "nonwhitespace_span": [low, high], "method": method,
                            "matched_source_text": article["body"][start:end],
                            "overlapping_chunk_ids": [pid for pid, _, _ in overlapping],
                            "complete_chunk_ids": complete, "minimal_chunk_covers": combinations})
    return occurrences


def category(occurrences):
    if not occurrences:
        return "unmatched_text"
    if len(occurrences) > 1:
        return "ambiguous_article_occurrence"
    row = occurrences[0]
    count = len(row["complete_chunk_ids"])
    if count > 1:
        return "multiple_complete_chunks"
    if count == 1:
        return row["method"] + "_single_chunk"
    return "requires_multiple_chunks" if row["minimal_chunk_covers"] else "uncovered_span"


def run(output, *, corpus_path=CORPUS, questions_path=DEFAULT_QUESTIONS,
        passages_path=DEFAULT_PASSAGES):
    if output.exists():
        raise FileExistsError(output)
    sources = json.loads(Path(corpus_path).read_bytes())
    articles = {a["url"]: a for a in sources}
    if len(articles) != len(sources):
        raise ValueError("Duplicate corpus URLs")
    questions = json.loads(Path(questions_path).read_bytes())
    passages = load_passages(passages_path)
    chunks = defaultdict(list)
    for passage in passages:
        chunks[passage["url"]].append(passage)
    if set(chunks) != set(articles):
        raise ValueError("Passage URLs and corpus URLs differ")
    offsets = {}
    for url, rows in chunks.items():
        rows.sort(key=lambda row: row["chunk_id"])
        offsets[url] = validate_offsets(articles[url], rows)
    rows_by_url = defaultdict(list)
    for i, question in enumerate(questions):
        for j, evidence in enumerate(question["evidence_list"]):
            rows_by_url[evidence.get("url")].append((i, j, evidence))

    results = []
    for url, records in rows_by_url.items():
        article = articles.get(url)
        normalized = normalize_with_offsets(article["body"]) if article is not None else None
        for i, j, evidence in records:
            fact = evidence.get("fact")
            matches = []
            if not isinstance(fact, str) or not any(char.isalnum() for char in fact):
                status = "missing_usable_fact"
            elif article is None:
                status = "unknown_article_url"
            else:
                matches = align_fact(article, chunks[url], offsets[url], normalized, fact)
                status = category(matches)
            results.append({
                "question_id": f"q_{i:04d}", "evidence_index": j, "article_url": url,
                "doc_id": chunks[url][0]["doc_id"] if article is not None else None,
                "fact": fact, "status": status, "occurrences": matches,
                "complete_chunk_ids": sorted({pid for match in matches for pid in match["complete_chunk_ids"]}),
                "article_metadata_differences": [
                    key for key in ("title", "author", "source", "category", "published_at")
                    if article is not None and key in evidence and evidence[key] != article.get(key)],
            })
    results.sort(key=lambda row: (row["question_id"], row["evidence_index"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
