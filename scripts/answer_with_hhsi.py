import argparse
from dataclasses import asdict
import json
from pathlib import Path

from src.hhsi.evidence_selection.reranking import Reranker
from src.hhsi.generation import GenerationConfig, answer_question
from src.hhsi.generation.gguf_backend import GGUFBackend
from src.hhsi.pipeline import QueryFeatures, read
from src.hhsi.retrieval.dense import file_hash
from src.hhsi.retrieval.frozen import CONFIGS, ROOT, FrozenRetriever


def main():
    parser = argparse.ArgumentParser(description='Rerank evidence and answer using the frozen OpenVINO and GGUF backends.')
    parser.add_argument("--query", required=True)
    parser.add_argument("--profile", default="fast")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--port", type=int, default=18793)
    parser.add_argument("--model", type=Path, default=ROOT / "models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
    parser.add_argument("--rerank-only", action="store_true")
    args = parser.parse_args()
    manifest = read(CONFIGS / "generation.json")
    retriever = FrozenRetriever(args.profile, index_path=args.index)
    vector, entities = ((None, ()) if retriever.configuration == "bm25"
                        else QueryFeatures().encode(args.query))
    pool = retriever.retrieve(vector, entities, manifest["capacity"], query_text=args.query)
    reranker = Reranker()
    if args.rerank_only:
        print(json.dumps(asdict(reranker.select(args.query, pool, retriever.passages, manifest["budget"]))))
        return
    config = GenerationConfig(**manifest["configuration"])
    model = GGUFBackend(args.port)
    served = Path(model.properties["model_path"]).resolve(strict=True)
    if served != args.model.resolve(strict=True) or file_hash(served) != config.model_fingerprint:
        raise RuntimeError("The server must use the frozen GGUF")
    if model.template_fingerprint != config.template_fingerprint:
        raise RuntimeError("The server chat template differs from the frozen template")
    if model.properties["default_generation_settings"]["n_ctx"] != manifest["context_window"]:
        raise RuntimeError("The server must use the frozen context window")
    ranking, generated = answer_question(args.query, pool, retriever.passages, manifest["budget"],
                                         reranker, config, model)
    context = asdict(generated["context"])
    context.pop("input_ids")
    generated["raw_output"] = generated["answer"]
    generated["answer"] = generated["answer"].strip()
    print(json.dumps(dict(generated, **model.last_execution, context=context,
                          selected=[asdict(p) for p in ranking.selected]),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
