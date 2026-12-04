import argparse
from collections import defaultdict
import json

import numpy as np

from src.hhsi.evidence_selection.metrics import evaluate
from src.hhsi.indexing.entities import DEFAULT_LABELS, normalize_entity
from src.hhsi.pipeline import QueryFeatures, read
from src.hhsi.retrieval.engine import CAPACITIES
from src.hhsi.retrieval.frozen import CONFIGS, ROOT, FrozenRetriever


def main():
    parser = argparse.ArgumentParser(description='Evaluate a frozen retriever on the pinned MultiHop-RAG held-out roster.')
    parser.add_argument("--profile", default="fast")
    args = parser.parse_args()
    config = read(CONFIGS / "evaluation.json")
    split = read(ROOT / config["split"])
    ids = split["test_ids"]
    raw = {f"q_{i:04d}": row for i, row in enumerate(read(ROOT / "data/raw/MultiHopRAG.json"))}
    development = split["development_ids"]
    if (len(ids) != 1578 or len(development) != 677 or set(ids) & set(development)
            or {qid for qid, row in raw.items() if row["evidence_list"]} != set(ids + development)):
        raise ValueError("Raw evidence eligibility differs from the frozen split")
    queries = [raw[qid]["query"] for qid in ids]
    retriever = FrozenRetriever(args.profile)
    if retriever.configuration == "bm25":
        vectors = [None] * len(ids)
        entities = [()] * len(ids)
    else:
        model = QueryFeatures()
        # Reuse the frozen pilot batch boundaries when encoding the roster.
        vectors = np.concatenate((model.encoder.encode_queries(queries[:32]),
                                  model.encoder.encode_queries(queries[32:])))
        entities = [sorted({normalize_entity(e.text) for e in doc.ents if e.label_ in DEFAULT_LABELS} - {""})
                    for doc in model.ner.pipe(queries, batch_size=64)]
    rankings = {capacity: [] for capacity in CAPACITIES}
    for query, vector, keys in zip(queries, vectors, entities, strict=True):
        for capacity in CAPACITIES:
            pool = retriever.retrieve(vector, keys, capacity, query_text=query)
            rankings[capacity].append([row.passage_id for row in pool.candidates])
    # Load gold evidence only after retrieval has finished.
    alignments = defaultdict(list)
    with (ROOT / config["alignments"]).open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            alignments[row["question_id"]].append(row)
    if any(len(alignments[qid]) != len(raw[qid]["evidence_list"]) for qid in ids):
        raise ValueError("Held-out alignment counts differ from raw references")
    results = []
    for capacity, group in rankings.items():
        values = [evaluate(ranking, alignments[qid], retriever.passages, (capacity,))[capacity]
                  for qid, ranking in zip(ids, group, strict=True)]
        results.append(dict(configuration=args.profile, capacity=capacity, questions=len(ids),
                            recall=float(np.mean([row["complete"] / row["total"] for row in values])),
                            all_hop_coverage=float(np.mean([row["complete"] == row["total"] for row in values])),
                            mrr=float(np.mean([row["mrr"] for row in values])),
                            complete_references=sum(row["complete"] for row in values),
                            total_references=sum(row["total"] for row in values),
                            complete_pools=sum(len(ranking) == capacity for ranking in group)))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
