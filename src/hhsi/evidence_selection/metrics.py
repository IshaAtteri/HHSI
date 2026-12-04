
from ..chunk_evaluation import fact_coverage


def evaluate(ids, facts, passages, budgets):
    ranks = {pid: i for i, pid in enumerate(ids, 1)}
    references = [fact_coverage(f["occurrences"], ranks, passages, budgets) for f in facts]
    first = [rank for rank, _ in references if rank is not None]
    return {k: dict(
        complete=sum(v[k] == 1 for _, v in references),
        partial=sum(0 < v[k] < 1 for _, v in references),
        total=len(facts),
        mrr=1 / min(first) if first and min(first) <= k else 0.,
        first=min(first, default=None),
        last=max(first) if len(first) == len(facts) and first else None,
        ranks=[rank for rank, _ in references],
    ) for k in budgets}
