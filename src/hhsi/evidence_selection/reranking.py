from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

from .baselines import SelectionPool, score_key

BUDGETS = (2, 4, 8, 16, 32)
CAPACITIES = (32, 64, 128)
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / (
    "configs/reranking.json"
)


@dataclass(frozen=True)
class SelectedPassage:
    passage_id: str
    text_ref: str
    original_rank: int
    retrieval_score: float
    reranking_score: float
    evidence_rank: int


@dataclass(frozen=True)
class RerankingResult:
    selected: tuple[SelectedPassage, ...]
    method: str
    score_source: str
    capacity: int
    candidate_count: int
    requested_budget: int
    shortfall: int
    scoring_ms: float
    selection_ms: float


def load_configuration(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if (config["schema_version"] != 1 or tuple(config["capacities"]) != CAPACITIES
            or tuple(config["budgets"]) != BUDGETS or config["method"] != "cross_encoder"):
        raise ValueError("Unsupported reranking configuration")
    return config


def rank_candidates(candidates, configuration, capacity, budget, *, scores=None):
    if type(capacity) is not int or capacity not in CAPACITIES or type(budget) is not int or budget not in BUDGETS:
        raise ValueError("Unsupported candidate capacity or selection budget")
    if budget > capacity or len(candidates) > capacity:
        raise ValueError("Budget and candidate count must fit the capacity")
    rows = {c.passage_id: c for c in candidates}
    if len(rows) != len(candidates):
        raise ValueError("Duplicate candidate passage")
    if any(type(c.rank) is not int or c.rank < 1 or not isfinite(c.score) for c in candidates):
        raise ValueError("Invalid original candidate rank or retrieval score")
    if scores is not None and (set(scores) != rows.keys() or not all(isfinite(s) for s in scores.values())):
        raise ValueError("Expected one finite score for each candidate and no extra scores")
    ordered = tuple(sorted(candidates, key=lambda c: (c.rank, c.passage_id)))
    if not ordered:
        return ()
    pool = SelectionPool("", configuration, capacity, ordered)
    return pool.select(min(budget, len(ordered)), scores)


class Reranker:
    """Explicit online, offline-cache, and retrieval-only entry points."""
    def __init__(self, config=None, scorer_factory=None):
        self.config = load_configuration() if config is None else config
        self.scoring = self.config["scoring"]
        self._factory = scorer_factory or open_frozen_scorer
        self._scorer = None

    def select(self, question, pool, passages, budget, *, mode="online", question_id=None, cache=None):
        if mode not in ("online", "offline", "original"):
            raise ValueError("Unknown reranking mode")
        candidates = tuple(pool.candidates)
        # Validate the request before resolving text or loading a scorer.
        before_validation = perf_counter()
        ids = rank_candidates(candidates, pool.configuration, pool.capacity, budget)
        validation_ms = (perf_counter() - before_validation) * 1000
        scores = None
        scoring_ms = 0.
        if mode != "original" and candidates:
            if not isinstance(question, str) or not question.strip():
                raise ValueError("A nonempty question is required")
            ordered = sorted(candidates, key=lambda c: (c.rank, c.passage_id))
            all_ids = tuple(c.passage_id for c in ordered)
            started = perf_counter()
            by_id = {c.passage_id: {"text": passages[c.text_ref]["text"]} for c in ordered}
            if any(not isinstance(p["text"], str) or not p["text"].strip() for p in by_id.values()):
                raise ValueError("Candidate text must be nonempty")
            if mode == "offline":
                if not isinstance(question_id, str) or not question_id or cache is None:
                    raise ValueError("Offline mode requires a question ID and a verified score cache")
                scores = {}
                for pid in all_ids:
                    key = score_key(question_id, pid, self.scoring, question, by_id[pid]["text"])
                    if key not in cache:
                        raise ValueError(f"Offline score missing or incompatible for {pid}")
                    scores[pid] = cache[key]
            else:
                if cache is not None:
                    raise ValueError("Pass a cache only in offline mode")
                if self._scorer is None:
                    scorer = self._factory(self.config)
                    if scorer.config != self.scoring:
                        raise ValueError("Online scorer differs from the frozen configuration")
                    self._scorer = scorer
                scores = self._scorer.score(question, all_ids, by_id)
            scoring_ms = (perf_counter() - started) * 1000
        begin = perf_counter()
        if scores is not None:
            ids = rank_candidates(candidates, pool.configuration, pool.capacity, budget, scores=scores)
        elif mode != "original" and candidates:
            raise ValueError("Scorer returned no scores")
        lookup = {c.passage_id: c for c in candidates}
        result = tuple(SelectedPassage(pid, lookup[pid].text_ref, lookup[pid].rank, lookup[pid].score,
                                       scores[pid] if scores is not None else lookup[pid].score, i)
                       for i, pid in enumerate(ids, 1))
        return RerankingResult(result, "original" if mode == "original" else "cross_encoder", mode,
                               pool.capacity, len(candidates), budget, budget-len(ids), scoring_ms,
                               validation_ms+(perf_counter()-begin)*1000)


def open_frozen_scorer(config):
    """Load the exact local OpenVINO snapshot and reuse the verified scoring routine."""
    import openvino as ov
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer


    scoring = config["scoring"]
    if scoring["precision"] != "ov-gpu-int8" or ov.__version__ != scoring["openvino"]:
        raise RuntimeError("Frozen OpenVINO GPU INT8 runtime required")
    snapshot = Path(hf_hub_download(scoring["export"], "openvino_model.xml",
                                    revision=scoring["revision"], local_files_only=True)).parent
    for name, expected in config["model_files"].items():
        with (snapshot/name).open("rb") as stream:
            if file_digest(stream, sha256).hexdigest() != expected["sha256"]:
                raise RuntimeError(f"Frozen scorer file mismatch: {name}")
    core = ov.Core()
    if scoring["device"] not in core.available_devices:
        raise RuntimeError("The frozen OpenVINO GPU device is unavailable")
    scorer = OpenVINOScorer()
    scorer.torch = torch
    torch.set_num_threads(scoring["threads"])
    scorer.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if type(scorer.tokenizer).__name__ != scoring["tokenizer"]:
        raise RuntimeError("Frozen tokenizer class mismatch")

    scorer.ov = core.compile_model(str(snapshot/"openvino_model.xml"), scoring["device"],
                                   {"PERFORMANCE_HINT":"LATENCY"})
    scorer.input_keys = {entry.any_name for entry in scorer.ov.inputs}
    scorer.batch_size = scoring["batch_size"]
    scorer.config = dict(scoring)
    return scorer

class OpenVINOScorer:
    def score(self, query, passage_ids, passages):
        texts = [passages[key]["text"] for key in passage_ids]
        tokens = self.tokenizer([query] * len(texts), texts, truncation=True, max_length=512)
        position = sorted(range(len(texts)), key=lambda i: len(tokens["input_ids"][i]))
        ordered = [None] * len(position)
        with self.torch.inference_mode():
            for start in range(0, len(position), self.batch_size):
                idx = position[start:start + self.batch_size]
                batch = self.tokenizer.pad([{key: values[i] for key, values in tokens.items()}
                                           for i in idx], padding=True,
                                           return_tensors="np")
                logits = self.ov({key: batch[key] for key in self.input_keys})[self.ov.output(0)].ravel().tolist()
                for i, score in zip(idx, logits, strict=True):
                    ordered[i] = score
        return dict(zip(passage_ids, ordered, strict=True))
