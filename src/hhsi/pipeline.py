import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .retrieval.frozen import CONFIGS, ROOT, FrozenRetriever, records


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def settings():
    return read(CONFIGS / "default.json")


def prepare(output=None):
    from .data.passages import build_passages

    setup = settings()
    source = read(ROOT / setup["corpus"])
    rows, report = build_passages(source, **setup["preprocessing"])
    if report["failures"]:
        raise ValueError("Passage preparation reported failures")
    path = Path(output) if output else ROOT / setup["passages"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def encoder():
    from .retrieval.dense import BGEEncoder

    setup = settings()["encoder"]
    return BGEEncoder(revision=setup["revision"], device="cpu", cpu_threads=setup["cpu_threads"])


def features():
    from .indexing.entities import load_entity_records
    from .indexing.similarity import load_passage_embeddings
    from .retrieval.common import load_passages
    from .retrieval.dense import DenseRetriever, file_hash

    setup = settings()
    passage_file = ROOT / setup["passages"]
    passages = load_passages(passage_file)
    embedding_file = ROOT / setup["embeddings"]
    if not embedding_file.exists():
        DenseRetriever(passages, encoder=encoder(), cache_path=embedding_file,
                       dataset_sha256=file_hash(passage_file))
    vectors, _ = load_passage_embeddings(embedding_file, passages, dataset_sha256=file_hash(passage_file))
    entity_file = ROOT / setup["entities"]
    if not entity_file.exists():
        from scripts.extract_entities import run
        run(passage_file, entity_file, expected_passages=len(passages), **setup["ner"])
    entities = load_entity_records(entity_file, passages)
    return passages, vectors, entities


def build(profile, output):
    from .indexing.build import index_arrays, save_index

    config = read(CONFIGS / f"{profile}.json")["runtime"]
    passages, vectors, rows = features()
    keys = [frozenset(e["normalized"] for e in row["entities"]) for row in rows]
    arrays = index_arrays(vectors, [p["passage_id"] for p in passages], keys,
                          config["leaf"], contiguous=config.get("contiguous", False))
    save_index(output, arrays, config)
    return Path(output)


class QueryFeatures:
    def __init__(self):
        from .indexing.entities import load_ner
        self.encoder = encoder()
        self.ner = load_ner(settings()["ner"]["model"])

    def encode(self, text):
        from .indexing.entities import DEFAULT_LABELS, normalize_entity

        vector = self.encoder.encode_queries([text])[0]
        keys = {normalize_entity(e.text) for e in self.ner(text).ents if e.label_ in DEFAULT_LABELS}
        return vector, keys - {""}


def cached_queries():
    config = read(CONFIGS / "evaluation.json")
    cache = ROOT / config["query_features"]
    manifest = read(cache / "manifest.json")
    ids = read(ROOT / config["split"])["development_ids"]
    from .retrieval.dense import file_hash, validate_embeddings
    if manifest["question_ids"] != ids or manifest["split_sha256"] != file_hash(ROOT / config["split"]):
        raise ValueError("Query feature roster differs from the validated development split")
    for name, expected in manifest["sha256"].items():
        if file_hash(cache / name) != expected:
            raise ValueError(f"Cached query feature checksum differs: {name}")
    vectors = validate_embeddings(np.load(cache / "embeddings.npy", allow_pickle=False), len(ids))
    with (cache / "entities.jsonl").open(encoding="utf-8") as stream:
        entities = list(map(json.loads, stream))
    if [row["question_id"] for row in entities] != ids:
        raise ValueError("Query entity roster differs from the validated development split")
    return {qid: (q, frozenset(row["entities"])) for qid, q, row in zip(ids, vectors, entities, strict=True)}


def main():
    parser = argparse.ArgumentParser(description='Build or load HHSI and retrieve a frozen candidate pool.')
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--output", type=Path)
    commands.add_parser("features")
    construct = commands.add_parser("build")
    construct.add_argument("--profile", choices=("fast", "balanced", "compact"), default="fast")
    construct.add_argument("--output", type=Path, required=True)
    for name in ("retrieve", "run"):
        command = commands.add_parser(name)
        command.add_argument("--profile", default="fast")
        command.add_argument("--index", type=Path)
        command.add_argument("--capacity", type=int, choices=settings()["capacities"], default=settings()["capacity"])
        group = command.add_mutually_exclusive_group(required=True)
        group.add_argument("--query")
        group.add_argument("--question-id")
        group.add_argument("--query-features", type=Path, help="JSON with embedding and normalized entities")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--profile", default="fast")
    evaluate.add_argument("--capacity", type=int, choices=settings()["capacities"], default=settings()["capacity"])
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.output))
    elif args.command == "features":
        passages, vectors, entities = features()
        print(json.dumps(dict(passages=len(passages), embedding_shape=vectors.shape, entity_records=len(entities))))
    elif args.command == "build":
        print(build(args.profile,args.output))
    elif args.command == "evaluate":
        from .development import evaluate_profile
        print(json.dumps(evaluate_profile(args.profile, args.capacity), indent=2))
    else:
        if args.command == "run" and not (ROOT / settings()["passages"]).exists():
            prepare()
        if args.command == "run" and args.profile in ("fast", "balanced", "compact"):
            path = args.index or ROOT / read(CONFIGS / f"{args.profile}.json")["index"]
            if not path.exists():
                build(args.profile, path)
        model = FrozenRetriever(args.profile, index_path=args.index)
        text = args.query
        if args.question_id:
            q, keys = cached_queries()[args.question_id]
            if model.configuration == "bm25":
                from .development import development_questions
                text = development_questions()[args.question_id]["query"]
        elif args.query_features:
            features_json = read(args.query_features)
            q, keys = features_json["embedding"], features_json["entities"]
        elif model.configuration == "bm25":
            q, keys = None, ()
        else:
            q, keys = QueryFeatures().encode(text)
        print(json.dumps(asdict(model.retrieve(q, keys, args.capacity, query_text=text)), ensure_ascii=True))


if __name__ == "__main__":
    main()
