from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .engine import CAPACITIES, load_index


ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs"


@dataclass(frozen=True)
class Candidate:
    passage_id: str
    score: float
    rank: int
    text_ref: str
    doc_id: str
    entities: tuple[str, ...]
    topic: int | None


@dataclass(frozen=True)
class CandidatePool:
    configuration: str
    capacity: int
    candidates: tuple[Candidate, ...]
    diagnostics: dict

    @property
    def count(self):
        return len(self.candidates)

    @property
    def shortfall(self):
        return self.capacity - self.count


def records(path):
    with path.open(encoding="utf-8") as stream:
        return {row["passage_id"]: row for row in map(json.loads, stream)}


class FrozenRetriever:
    def __init__(self, configuration="fast", *, index_path=None):
        entries = {name: json.loads((CONFIGS / f"{name}.json").read_text(encoding="utf-8"))
                   for name in ("fast", "balanced", "compact")}
        entries.update({entry["id"]: entry for entry in list(entries.values())})
        entries.update(json.loads((CONFIGS / "baselines.json").read_text(encoding="utf-8")))
        if configuration not in entries:
            raise ValueError(f"Unknown retrieval configuration: {configuration}")
        entry = entries[configuration]
        self.configuration = entry["id"]

        self.passages = records(ROOT / "data/processed/multihoprag_passages.jsonl")
        entities = records(ROOT / "data/processed/entities/multihoprag_entities.jsonl")
        self.entities = {pid: tuple(sorted({item["normalized"] for item in row["entities"]}))
                         for pid, row in entities.items()}
        self.topics = {}
        if self.configuration == "bm25":
            from src.hhsi.retrieval.bm25 import BM25Retriever
            self.runtime = BM25Retriever(self.passages.values(), **entry["parameters"])
            return
        self.runtime = load_index(Path(index_path) if index_path else ROOT / entry["index"], entry["runtime"])
        arrays = self.runtime.a
        if "entry_start" in arrays:
            for topic, (start, stop) in enumerate(zip(arrays["entry_start"], arrays["entry_start"][1:])):
                self.topics.update(dict.fromkeys(arrays["entry_members"][start:stop], topic))

    def retrieve(self, vector, entities, capacity, *, query_text=None):
        if type(capacity) is not int or capacity not in CAPACITIES:
            raise ValueError("Capacity must be 32, 64 or 128")
        if self.configuration == "bm25":
            hits = self.runtime.search(query_text, capacity)
            rows = [(hit["passage_id"], hit["score"], None) for hit in hits]
            diagnostics = {}
        else:
            vector = np.asarray(vector, dtype=np.float32)
            if vector.shape != (768,) or not np.isfinite(vector).all():
                raise ValueError("Expected a finite 768-dimensional query vector")
            keys = frozenset(entities)
            selected, scores, access, work = self.runtime.retrieve(vector, keys, capacity)
            rows = [(str(self.runtime.pids[i]), float(score), self.topics.get(i))
                    for i, score in zip(selected, scores, strict=True)]
            diagnostics = {"work": work, "accessible_count": self.runtime.n if access is None else len(access)}
        candidates = tuple(
            Candidate(pid, score, rank, pid, self.passages[pid]["doc_id"], self.entities.get(pid, ()), topic)
            for rank, (pid, score, topic) in enumerate(rows, 1)
        )
        return CandidatePool(self.configuration, capacity, candidates, diagnostics)

