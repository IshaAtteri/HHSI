# Hybrid Hierarchical Semantic Indexing for Multi-Hop Retrieval-Augmented Generation (HHSI)

**Michigan State University | CSE 842 – Natural Language Processing**

## Abstract

Retrieval-Augmented Generation (RAG) often struggles to recover interconnected evidence distributed across multiple documents. HHSI combines semantic similarity and entity-level relatedness for hierarchical clustering, selective topic routing, and embedding quantization to improve multi-hop retrieval efficiency.

Evaluation on MultiHop-RAG demonstrates competitive evidence coverage while reducing index storage by up to 77.6% and cached-feature retrieval latency by up to 31.1% compared to flat dense retrieval.

## Technologies and Libraries

- Python 3.13
- NumPy and SciPy
- PyTorch
- Hugging Face Transformers
- spaCy
- rank-bm25
- OpenVINO
- llama.cpp with Vulkan

**Models:** BGE-base-en-v1.5, BGE-reranker-base, and Qwen2.5-1.5B-Instruct.

**Datasets:** MultiHop-RAG and HotpotQA.

## Installation and Setup

Run the following commands from the repository root. Python 3.13 is recommended.

### Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### Prepare Datasets and Models

```powershell
python -m scripts.setup_runtime data
python -m scripts.setup_runtime models
python -m scripts.setup_runtime evaluation
```

These commands download the required datasets and models and prepare the evaluation artifacts.

## Usage

### Retrieval

```powershell
python -m src.hhsi.pipeline retrieve --profile fast --capacity 128 --query "Your question"
```

Available HHSI profiles:

| Profile | Argument | Compression |
|---|---|---|
| HHSI-Fast | `fast` | INT8 |
| HHSI-Balanced | `balanced` | Residual INT4 |
| HHSI-Compact | `compact` | Packed INT4 |

Baseline options: `bm25`, `control_flat_bge`, and `control_flat_hybrid`.

Supported retrieval capacities: 32, 64, and 128.

### Evaluation

Development-set evaluation:

```powershell
python -m src.hhsi.pipeline evaluate --profile fast --capacity 128
```

Held-out evaluation:

```powershell
python -m scripts.evaluate_heldout_retrieval --profile fast
```

### Reranking

```powershell
python -m scripts.answer_with_hhsi --profile fast --rerank-only --query "Your question"
```

### Answer Generation

Install the llama.cpp backend:

```powershell
python -m scripts.setup_runtime llama
```

Start the inference server in a separate terminal:

```powershell
.\.cache\llama\vulkan\llama-server.exe -m .\models\qwen2.5-1.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 18793 -c 4096 -t 4 -tb 4 -np 1 -ngl 99
```

Generate an answer:

```powershell
python -m scripts.answer_with_hhsi --profile fast --port 18793 --query "Your question"
```

Reranking requires a compatible OpenVINO GPU device, while answer generation additionally requires Vulkan support.

## Repository Structure

| Directory | Description |
|---|---|
| `src/hhsi/` | Core HHSI implementation |
| `scripts/` | Setup and execution scripts |
| `configs/` | Model and experiment configurations |
| `data/` | Processed data and retrieval indexes |
| `results/` | Experimental results and figures |

## Repository Information

This repository was created to consolidate the final HHSI implementation into a clean and organized codebase. The original development repository contained intermediate experiments, unused implementations, and temporary artifacts accumulated throughout the research process.

The final repository contains the core implementation, frozen retrieval indexes, evaluation scripts, and experimental results. Supplementary experiments without standalone execution scripts are included as archived results.

The implementation was developed and evaluated on Windows. Setup and execution commands have been checked against the source code.