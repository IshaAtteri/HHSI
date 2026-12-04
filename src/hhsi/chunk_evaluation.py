from statistics import mean

from .evaluation import evaluate_rows


def coverage_length(intervals):
    covered = end = 0
    for low, high in sorted(intervals):
        covered += max(0, high - max(end, low))
        end = max(end, high)
    return covered


def fact_coverage(occurrences, ranks, passages, cutoffs):
    """Use the best occurrence at each cutoff and the earliest complete rank."""
    first_complete = None
    best = {k: 0.0 for k in cutoffs}
    for occurrence in occurrences:
        start, end = occurrence["nonwhitespace_span"]
        length = end - start
        spans = []
        for pid in occurrence["overlapping_chunk_ids"]:
            if pid in ranks:
                passage = passages[pid]
                spans.append((ranks[pid], max(start, passage["source_start"]),
                              min(end, passage["source_end"])))
        spans.sort()
        covered = []
        completed = None
        for rank, low, high in spans:
            covered.append((low, high))
            if coverage_length(covered) == length:
                completed = rank
                break
        if completed is not None and (first_complete is None or completed < first_complete):
            first_complete = completed
        for k in cutoffs:
            best[k] = max(best[k], coverage_length((low, high) for rank, low, high in spans if rank <= k)
                          / length)
    return first_complete, best


def evaluate_chunks(rankings, questions, passages, alignments, *, question_ids=None, cutoffs=(5, 10, 20, 50), allow_short_rankings=False):
    """Keep article metrics intact and add per-reference chunk coverage."""
    if question_ids is None:
        question_ids = [f"q_{i:04d}" for i in range(len(questions))]
    _, article_rows = evaluate_rows(rankings, questions, passages, cutoffs, question_ids=question_ids,
                                    allow_short_rankings=allow_short_rankings)
    lookup = {row["passage_id"]: row for row in passages}
    per_question = []
    for ranking, question, article in zip(rankings, questions, article_rows, strict=True):
        key = ranking["question_id"]
        gold = question["evidence_list"]
        facts = alignments.get(key, [])
        if len(facts) != len(gold):
            raise ValueError(f"{key}: wrong number of aligned facts")
        ranks = {row["passage_id"]: row["rank"] for row in ranking["results"]}
        fact_rows = []
        for i, (fact, annotation) in enumerate(zip(facts, gold, strict=True)):
            if (fact["evidence_index"], fact["article_url"], fact["fact"]) != (
                    i, annotation["url"], annotation["fact"]):
                raise ValueError(f"{key}: alignment and annotation identity differ at {i}")
            if not fact["occurrences"]:
                raise ValueError(f"{key}: reference {i} has no usable aligned occurrence")
            for occurrence in fact["occurrences"]:
                start, end = occurrence["nonwhitespace_span"]
                ids = occurrence["overlapping_chunk_ids"]
                if not 0 <= start < end or not ids or len(set(ids)) != len(ids):
                    raise ValueError(f"{key}: invalid occurrence span or duplicate chunk")
                clips = []
                for pid in ids:
                    passage = lookup.get(pid)
                    if passage is None or passage["url"] != annotation["url"]:
                        raise ValueError(f"{key}: unknown or incorrectly sourced alignment passage")
                    low = max(start, passage["source_start"])
                    high = min(end, passage["source_end"])
                    if low >= high:
                        raise ValueError(f"{key}: alignment passage falls outside occurrence")
                    clips.append((low, high))
                if coverage_length(clips) != end - start:
                    raise ValueError(f"{key}: alignment occurrence is not covered by its chunks")
            completion_rank, fractions = fact_coverage(fact["occurrences"], ranks, lookup, cutoffs)
            fact_rows.append({"evidence_index": i, "article_url": fact["article_url"],
                              "alignment_status": fact["status"], "completion_rank": completion_rank,
                              "coverage_at_k": {str(k): value for k, value in fractions.items()}})
        chunk = None
        if gold:
            chunk = {}
            for k in cutoffs:
                fractions = [row["coverage_at_k"][str(k)] for row in fact_rows]
                completions = [r["completion_rank"] for r in fact_rows
                               if r["completion_rank"] is not None and r["completion_rank"] <= k]
                incomplete = [value for value in fractions if value < 1]
                complete_count = len(completions)
                if complete_count != len(gold) - len(incomplete):
                    raise ValueError(f"{key}: inconsistent fact coverage")
                chunk[str(k)] = {
                    "recall": complete_count / len(gold),
                    "all_hop_coverage": float(complete_count == len(gold)),
                    "mrr": 1 / min(completions) if completions else 0.0,
                    "complete_facts": complete_count, "partial_facts": sum(0 < v < 1 for v in fractions),
                    "unseen_facts": sum(v == 0 for v in fractions),
                    "incomplete_coverage_sum": sum(incomplete),
                }
        per_question.append({"question_id": key, "question_type": question.get("question_type"),
                             "evidence_references": len(gold), "article": article["metrics"],
                             "chunk": chunk, "facts": fact_rows})
    return per_question


def summarize(rows, cutoffs):
    """Compare the same evidence-bearing questions at each cutoff."""
    eligible = [row for row in rows if row["evidence_references"]]
    metrics = {}
    for k in map(str, cutoffs):
        article, chunk = {}, {}
        for name in ("recall", "mrr", "all_hop_coverage"):
            article[name] = mean(row["article"][k][name] for row in eligible)
            chunk[name] = mean(row["chunk"][k][name] for row in eligible)
        incomplete = sum(row["chunk"][k]["partial_facts"] + row["chunk"][k]["unseen_facts"] for row in eligible)
        metrics[k] = {
            "article": article, "chunk": chunk, "chunk_minus_article": {n: chunk[n] - article[n] for n in article},
            "previously_fully_covered_now_incomplete": sum(
                row["article"][k]["all_hop_coverage"] and not row["chunk"][k]["all_hop_coverage"]
                for row in eligible),
            "complete_references": sum(row["chunk"][k]["complete_facts"] for row in eligible),
            "partial_references": sum(row["chunk"][k]["partial_facts"] for row in eligible),
            "unseen_references": sum(row["chunk"][k]["unseen_facts"] for row in eligible),
            "mean_incomplete_reference_coverage": (sum(row["chunk"][k]["incomplete_coverage_sum"] for row in eligible)
                                                   / incomplete if incomplete else None),
        }
    return {"questions": len(rows), "evaluated_questions": len(eligible),
            "excluded_no_evidence": len(rows) - len(eligible),
            "evidence_references": sum(row["evidence_references"] for row in eligible),
            "metrics_at_k": metrics}
