import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile

from huggingface_hub import hf_hub_download, snapshot_download
from src.hhsi.pipeline import prepare, read, settings
from src.hhsi.retrieval.dense import file_hash
from src.hhsi.retrieval.frozen import CONFIGS, ROOT


DATASET = "yixuantt/MultiHopRAG"
DATA_REVISION = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
DATA_FILES = {
    "corpus.json": "20b61b5ab84de84a927420c5d265b7ec8d859ae49980699958a787ade9e4d28f",
    "MultiHopRAG.json": "03cfb4926461f868684903aadc8024447bdda5bb3f6804741424cce338515bff",
}
PASSAGE_SHA256 = "b2a722145e4df81d733b89b6e84e7cff4b6669a82335354180f0774f568d09bf"
ALIGNMENT_SHA256 = "e2ac27c3b9b078a0921d478403c7e5ca6a134f0d4951935e09e53c131d36faea"
LLAMA_ARCHIVE = "llama-b12969-bin-win-vulkan-x64.zip"
LLAMA_SHA256 = "3fee05b4c7123a20a4a4c314b117ad87c31191565ed5baf84af90ee0766a344f"


def verify(path, digest, size=None):
    if (size is not None and path.stat().st_size != size) or file_hash(path) != digest:
        raise ValueError(f"Artifact fingerprint differs: {path}")


def install_file(source, dest, digest, size=None):
    if not dest.exists():
        verify(source, digest, size)
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(dest.suffix + ".part")
        shutil.copyfile(source, temp)
        temp.replace(dest)
    verify(dest, digest, size)


def download_data():
    for name, digest in DATA_FILES.items():
        cached = hf_hub_download(DATASET, name, repo_type="dataset", revision=DATA_REVISION)
        install_file(Path(cached), ROOT / "data/raw" / name, digest)


def prepare_evaluation():
    from scripts.align_gold_facts import run

    passages = ROOT / settings()["passages"]
    if not passages.exists():
        prepare()
    verify(passages, PASSAGE_SHA256)
    evaluation = read(CONFIGS / "evaluation.json")
    alignment = ROOT / evaluation["alignments"]
    if not alignment.exists():
        run(alignment)
    verify(alignment, ALIGNMENT_SHA256)
    questions = read(ROOT / "data/raw/MultiHopRAG.json")
    dev = ROOT / evaluation["development_queries"]
    ids = read(ROOT / evaluation["split"])["development_ids"]
    expected = []
    for qid in ids:
        item = questions[int(qid.removeprefix("q_"))]
        expected.append(dict(question_id=qid, query=item["query"], question_type=item["question_type"]))
    if dev.exists():
        with dev.open(encoding="utf-8") as stream:
            if list(map(json.loads, stream)) != expected:
                raise ValueError("Development question file differs from frozen roster")
    else:
        with dev.open("x", encoding="utf-8", newline="\n") as stream:
            for item in expected:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")


def download_models():
    dense = settings()["encoder"]
    snapshot_download(dense["name"], revision=dense["revision"],
                      allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                                      "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"])
    ner = "en_core_web_sm-3.8.0"
    subprocess.run([sys.executable, "-m", "pip", "install",
                    f"https://github.com/explosion/spacy-models/releases/download/{ner}/{ner}-py3-none-any.whl"],
                   check=True)
    reranker = read(CONFIGS / "reranking.json")
    scoring = reranker["scoring"]
    for name, fingerprints in reranker["model_files"].items():
        path = Path(hf_hub_download(scoring["export"], name, revision=scoring["revision"]))
        verify(path, fingerprints["sha256"], fingerprints["bytes"])
    gguf = read(CONFIGS / "gguf_model.json")
    name = gguf["url"].rsplit("/", 1)[-1]
    dest = ROOT / "models" / name
    if dest.exists():
        verify(dest, gguf["sha256"], gguf["bytes"])
    else:
        cached = hf_hub_download(gguf["model"], name, revision=gguf["revision"])
        install_file(Path(cached), dest, gguf["sha256"], gguf["bytes"])


def download_llama():
    dest = ROOT / ".cache/llama/vulkan"
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / LLAMA_ARCHIVE
    if not archive.exists():
        temp = archive.with_suffix(".part")
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/b12969/{LLAMA_ARCHIVE}"
        with urlopen(url, timeout=180) as source, temp.open("wb") as out:
            shutil.copyfileobj(source, out)
        verify(temp, LLAMA_SHA256)
        temp.replace(archive)
    verify(archive, LLAMA_SHA256)
    with ZipFile(archive) as zipped:
        zipped.extractall(dest)


def main():
    parser = argparse.ArgumentParser(description='Acquire pinned data, models, or the frozen llama.cpp Windows Vulkan build.')
    parser.add_argument("component", choices=("data", "evaluation", "models", "llama"))
    command = parser.parse_args().component
    actions = {"data": download_data, "evaluation": prepare_evaluation,
               "models": download_models, "llama": download_llama}
    actions[command]()


if __name__ == "__main__":
    main()
