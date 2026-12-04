from collections import defaultdict
import json
import re

import numpy as np

from .chunk_evaluation import evaluate_chunks
from .pipeline import cached_queries, read
from .retrieval.common import make_result
from .retrieval.frozen import CONFIGS, ROOT, FrozenRetriever


def development_questions():
    config = read(CONFIGS / "evaluation.json")
    ids = read(ROOT / config["split"])["development_ids"]
    with (ROOT / config["development_queries"]).open(encoding="utf-8") as stream:
        rows = {r["question_id"]: r for r in map(json.loads, stream)}
    if list(rows) != ids:
        raise ValueError("Development question file differs from split")
    return rows


def _evaluate(profile, capacity, cutoffs):
    config = read(CONFIGS / "evaluation.json")
    questions = development_questions()
    features = cached_queries()
    alignment = defaultdict(list)
    header = re.compile(rb'^\s*\{\s*"question_id"\s*:\s*"(q_[0-9]+)"')
    with (ROOT / config["alignments"]).open("rb") as stream:
        for line in stream:
            match = header.match(line)
            if not match:
                raise ValueError("Invalid evidence alignment record")
            qid = match[1].decode("ascii")
            if qid in questions:
                alignment[qid].append(json.loads(line))
    retriever = FrozenRetriever(profile)
    ranks, used_questions = [], []
    for qid, meta in questions.items():
        alignment[qid].sort(key=lambda x: x["evidence_index"])
        q, keys = features[qid]
        pool = retriever.retrieve(q, keys, capacity, query_text=meta["query"])
        question = dict(query=meta["query"], question_type=meta["question_type"],
                        evidence_list=[dict(url=r["article_url"], fact=r["fact"]) for r in alignment[qid]])
        used_questions.append(question)
        results = [make_result(retriever.passages[c.passage_id], c.score, c.rank) for c in pool.candidates]
        ranks.append(dict(question_id=qid, **question, results=results))
    raw = evaluate_chunks(ranks, used_questions, list(retriever.passages.values()), alignment,
                          question_ids=list(questions), cutoffs=cutoffs, allow_short_rankings=True)
    return {k: dict(configuration=retriever.configuration, capacity=k, questions=len(raw),
                    **{key: float(np.mean([row["chunk"][str(k)][key] for row in raw]))
                       for key in ("recall", "all_hop_coverage", "mrr")}) for k in cutoffs}


def evaluate_profile(profile, capacity):
    return _evaluate(profile, capacity, (capacity,))[capacity]


def flat_bge_cutoff_audit():
    """Audit historical prefixes of the operational 128-candidate ranking."""
    return _evaluate("control_flat_bge", 128, (32, 50, 64, 128))
