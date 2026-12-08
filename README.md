# ragkit

A reusable toolkit for grounded retrieval-augmented generation: every claim cites a passage, and the pipeline abstains when the documents do not support an answer. Each stage (chunker, embedder, retriever, reranker, generator, abstention gates, verifier, judge) is picked in YAML, so a project brings only its corpus, configs and eval set.

[![ci](https://github.com/MAJIIDMN/ragkit/actions/workflows/ci.yml/badge.svg)](https://github.com/MAJIIDMN/ragkit/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Projects built on it:

| Project | What it adds |
|---|---|
| [RAG-say-no](https://github.com/MAJIIDMN/RAG-say-no) | The FastAPI docs corpus and the E001–E007 ablation on answering vs abstaining |

## Pipeline

```mermaid
flowchart LR
    Q[Question] --> R[Retrieve<br/>BM25 / dense / hybrid RRF]
    R --> RR[Rerank<br/>none / lexical / cross-encoder]
    RR --> G1{Top score ≥ τ?}
    G1 -- no --> A[Abstain + reason]
    G1 -- yes --> GEN[Generate<br/>structured claims + quotes]
    GEN --> G2{Status answered?}
    G2 -- no --> A
    G2 -- yes --> V[Verify<br/>verbatim quote / LLM]
    V --> G3{Any claim<br/>supported?}
    G3 -- no --> A
    G3 -- yes --> ANS[Answer + cited URLs]
```

- **Retrieve:** BM25 (`bm25s`), dense (bge-small-en-v1.5), or both fused with Reciprocal Rank Fusion
  (k = 60).
- **Rerank:** cross-encoder ms-marco-MiniLM-L6-v2 with a sigmoid score in [0, 1], so the score can
  serve as a threshold.
- **Abstention gates:** a rerank score threshold picked on `calib`, an optional LLM
  context-sufficiency check, and the generator's `insufficient_context` status.
- **Generate:** the LLM returns structured JSON with claims, passage IDs and quotes. An extractive
  baseline without an LLM covers CI.
- **Verify:** claims whose quote is not verbatim in the cited passage are dropped.

Each stage is picked in config (`{impl: name, ...params}`), not by editing the pipeline. Design
decisions and their alternatives: [docs/architecture.md](docs/architecture.md).

## Start a project

1. Create the project in its own repository and depend on a tagged release:

   ```toml
   [project]
   dependencies = ["ragkit[llm,evals,api]"]   # extras: llm, ml, evals, api

   [tool.uv.sources]
   ragkit = { git = "https://github.com/MAJIIDMN/ragkit", tag = "v0.2.0" }
   ```

   For real embedders and rerankers add the `ml` extra; see this repo's `pyproject.toml` for the CPU-only torch index.
2. Write a preprocessing script that emits Markdown, text, HTML or PDF files with `title`, `url` and `source` front matter into `data/processed/<name>/`. The loader reads that front matter for citations, and `source` (e.g. `mydocs@<commit>`) ends up in index manifests and run metadata.
3. Copy `configs/toy.yaml` to `configs/base.yaml` and set `corpus.path`, the chunker and the models.
4. Write a JSONL eval set with `dev`, `calib` and `test` splits grouped by page (format: `evals/datasets/toy.jsonl`), and run `ragkit evalset check -c configs/base.yaml -e evals/datasets/<name>.jsonl` until it reports `0 problems`.
5. Add one config per experiment that lists only its change (`extends`), then:

   ```bash
   uv run ragkit ingest -c configs/experiments/rerank.yaml
   uv run ragkit eval -c configs/experiments/rerank.yaml -e evals/datasets/<name>.jsonl --split test
   uv run ragkit tune -c configs/experiments/rerank.yaml -e evals/datasets/<name>.jsonl   # calib only
   uv run ragkit report --split test --prefix E
   uv run ragkit serve -c configs/base.yaml                                               # POST /ask
   ```

Project-specific stages live in the project's own package and load through `plugins:`; see [docs/extending.md](docs/extending.md).

## Configuration

**Environment (`.env`).** The LLM provider is not locked in. `openai_compatible` targets endpoints
that follow the OpenAI API (e.g. OpenRouter, vLLM, Ollama), and `anthropic` uses the Anthropic SDK.

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `openai_compatible`, `anthropic` or `fake` |
| `LLM_MODEL`, `LLM_BASE_URL`, `LLM_API_KEY` | Generator model and endpoint |
| `LLM_STRUCTURED_MODES` | Structured output fallback order: `json_schema,json_object,text` |
| `LLM_INPUT_PRICE_PER_MTOK`, `LLM_OUTPUT_PRICE_PER_MTOK` | Price per million tokens, for `$/query` in reports |
| `JUDGE_*` | Same as `LLM_*` for the judge; empty means inherit from `LLM_*` |
| `HF_TOKEN` | Optional, for Hugging Face downloads |

**YAML configs.** A project keeps its defaults in a base config; a variant uses `extends` and lists
only what it changes. When a variant switches a stage's `impl`, the parent's params for that stage are
dropped.

```yaml
# configs/experiments/rerank.yaml
extends: ../base.yaml
name: rerank
reranker: {impl: cross_encoder}
```

One-off overrides: `ragkit eval -c configs/toy.yaml -e evals/datasets/toy.jsonl -o retrieval.context_size=8`.

| Stage | Built-in implementations |
|---|---|
| `chunker` | `markdown_heading`, `fixed` |
| `embedder` | `hashing` (offline), `sentence_transformers` |
| `retriever` | `bm25`, `dense`, `hybrid` |
| `reranker` | `none`, `lexical`, `cross_encoder` |
| `generator` | `extractive`, `llm` (`allow_abstain: false` for the naive prompt) |
| `verifier` | `none`, `quote`, `llm` |
| `judge` | `lexical` (offline), `llm` |

Project-specific stages register from your own package through `plugins: [my_project.stages]`.

## Develop

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/). The fictional Quokka docs in `data/toy`, `configs/toy.yaml` and `evals/datasets/toy.jsonl` keep tests and CI offline.

```bash
make setup        # core + llm + evals + api extras
make hooks lint test
make test-slow    # real embedding and reranker models (needs make setup-ml, ~200 MB once)
make eval         # offline eval on the toy corpus
docker compose up # API for CONFIG (default configs/toy.yaml) on :8000
```

A change belongs here only if it helps every project (say, a PDF-aware chunker). Bump `PROMPT_VERSION` in `src/ragkit/generation/prompts.py` on every prompt change. Release with a new tag, then bump it in the projects.

## License

MIT ([LICENSE](LICENSE)). Default models, downloaded on first use: BAAI/bge-small-en-v1.5 (MIT) and cross-encoder/ms-marco-MiniLM-L6-v2 (Apache-2.0).
