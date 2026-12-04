from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class SelectionPool:
    question_id: str
    configuration: str
    capacity: int
    candidates: tuple

    def __post_init__(self):
        if not isinstance(self.candidates, tuple) or len(self.candidates) > self.capacity:
            raise ValueError("Expected a fixed candidate tuple within capacity")

    def select(self, budget, scores=None):
        if not 0 < budget <= len(self.candidates):
            raise ValueError("Invalid selection budget")
        unique = {}
        for candidate in self.candidates:
            unique.setdefault(candidate.passage_id, candidate)
        if scores is None:
            return tuple(unique)[:budget]
        if any(not isfinite(scores[pid]) for pid in unique):
            raise ValueError("Expected finite relevance scores")
        return tuple(sorted(unique, key=lambda pid: (-scores[pid], unique[pid].rank, pid)))[:budget]


def score_key(qid, pid, scoring_configuration, query, passage):
    return digest([qid, pid, scoring_configuration, digest([query, passage])])
