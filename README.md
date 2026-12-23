*This project has been created as part of the 42 curriculum by cyakisan.*

# RAG against the machine

## Description

This project builds a local Retrieval-Augmented Generation (RAG) system for
answering questions about the vLLM codebase. It indexes source files, retrieves
relevant passages with BM25, and can pass those passages to the
`Qwen/Qwen3-0.6B` language model to generate an answer grounded in the
retrieved context.

The pipeline has four stages: indexing documents, retrieving relevant source
locations for a question, generating an answer from the retrieved text, and
evaluating retrieval quality against reference sources.

## System architecture

```text
data/raw/
   │
   ▼
Chunker ──► source chunks ──► BM25 tokenization and indexing
                                  │
                    ┌─────────────┴──────────────┐
                    ▼                            ▼
        data/processed/indices.json   data/processed/bm25s/
                    │                            │
Question ──► Researcher ─────────────────────────┘
                    │
                    ├──► ranked source locations ──► search JSON
                    │
                    └──► source text + question ──► Qwen ──► answer JSON
```

`RAGCLI` exposes the pipeline through Python Fire. `Chunker` creates source
spans; `Researcher` tokenizes and retrieves them; `Answerer` supplies retrieved
text to the model. Pydantic models in `src/data_models.py` validate the data
exchanged between stages, and `FileManager` handles source and JSON files.

## Chunking strategy

The indexer reads `.py`, `.md`, and `.txt` files under `data/raw/`. Chunk size
defaults to 2,000 characters and can be set from 100 to 2,000 characters with
the `--max_chunk_size` CLI option.

- **Markdown and text:** chunks prefer a paragraph boundary (`\n\n`) inside
  the maximum-size window. Adjacent chunks overlap by approximately one
  eighth of the preceding chunk to retain context at boundaries.
- **Python:** the indexer parses files with Python's `ast` module and extracts
  top-level functions, asynchronous functions, and classes. Decorator lines
  are included. Definitions longer than the configured maximum are split
  into character windows. If parsing fails, the file falls back to the text
  chunker.

The Python AST strategy does not create separate chunks for module-level
imports, constants, assignments, or other code outside top-level function
and class definitions. This is a known limitation when a question's evidence
is only in those parts of a file.

Each chunk stores its corpus-relative `file_path` and first and last character
indices. The source text is read from those locations when building the BM25
index or preparing answer context.

## Retrieval method

The project uses the lexical BM25 implementation from `bm25s`. It does not
currently use embeddings or a semantic reranker.

During indexing, chunk text is lowercased and tokenized. Common CamelCase
boundaries and punctuation are handled, tokens shorter than three characters
are removed, and common Python keywords are filtered for Python files.
Filename tokens are added repeatedly to give filename matches additional
weight. At query time, the question is tokenized and BM25 ranks the chunks.

The BM25 index is saved in `data/processed/bm25s/`. The matching ordered
source-location metadata is saved in `data/processed/indices.json`; both are
required for retrieval.

## Instructions

### Requirements

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/)
- The provided vLLM corpus in `data/raw/`
- Sufficient disk space for dependencies and the Qwen model weights

### Installation

Run from the repository root:

```bash
uv sync
```

The first answer-generation run downloads `Qwen/Qwen3-0.6B` through
Transformers. PyTorch is configured to use its CPU package index in
`pyproject.toml`.

The CLI is built with Python Fire and is invoked as:

```text
uv run python -m src <command> [options]
```

Run commands from the repository root so the project's relative data paths
resolve correctly. The `search`, `answer`, `search_dataset`, and
`answer_dataset` commands accept a `--save_directory` option; output
directories are created automatically. Single-query commands write their
result to `single_query.json` inside the selected directory. Dataset commands
also accept CLI options for their input paths.

## Example usage

### 1. Build the index

Run once after placing the corpus in `data/raw/`, and again whenever the
corpus or chunk-size setting changes:

```bash
uv run python -m src index --max_chunk_size 2000
```

The command saves the BM25 index and chunk metadata under `data/processed/`.
The Makefile shortcut accepts a chunk-size override:

```bash
make index MAX_CHUNK_SIZE=1500
```

### 2. Search a single question

```bash
uv run python -m src search "How do I load a LoRA adapter?" \
  --k 5 \
  --save_directory data/output/search_results/UnansweredQuestions
```

The result is written to `single_query.json` in the selected directory.

### 3. Search a whole dataset

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

The output filename is taken from the input dataset filename. The output
conforms to `StudentSearchResults`, with a question ID, question, retrieved
source locations, and requested `k` for each search.

Keep the output directory scoped by dataset (for example,
`UnansweredQuestions` or `AnsweredQuestions`) so datasets with the same
filename do not overwrite each other's results.

### 4. Generate answers

For one question:

```bash
uv run python -m src answer "How do I load a LoRA adapter?" \
  --k 5 \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

For a dataset of search results:

```bash
uv run python -m src answer_dataset \
  --student_search_results_path \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory \
    data/output/search_results_and_answer/UnansweredQuestions
```

The answer dataset preserves the retrieved source locations and adds an
`answer` field. Generation runs locally on CPU.

### 5. Evaluate retrieval

The project provides a local evaluation command:

```bash
uv run python -m src evaluate \
  --student_search_results_path \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path \
    data/datasets/AnsweredQuestions/dataset_docs_public.json
```

Use the course evaluator for the official Recall@k score. For example, when
its executable is available at `./moulinette/moulinette`:

```bash
./moulinette/moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 \
  --max_context_length 2000
```

The local `evaluate` command is only a development helper; use the course
evaluator as the authority for official results. The course evaluator must
not be imported or called by the project implementation.

### Makefile shortcuts

```bash
make install
make index
make search QUERY="How do I load a LoRA adapter?" K=5
make search_dataset \
  DATASET_PATH=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  SAVE_DIRECTORY=data/output/search_results/UnansweredQuestions \
  K=10
make lint
make lint-strict
make clean
```

## Performance analysis

The following Recall@k measurements were reported by the course evaluator for
the generated public-dataset search-result files:

| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|
| Docs | 100 | 61.0% | 82.0% | **90.0%** | 93.0% |
| Code | 99 | 45.5% | 68.7% | **75.8%** | 77.8% |

The required Recall@5 thresholds are 80% for documentation questions and
50% for code questions. The reported results exceed both thresholds for the
tested corpus and index.

Indexing time and throughput were not measured in a controlled benchmark for
this README. The BM25 index is persisted so each query does not need to
re-tokenize and re-index the corpus. Indexing and batch-search timings should
still be measured on the evaluation machine.

## Design decisions

- **BM25 for lexical retrieval:** it is lightweight, CPU-compatible, and
  useful for exact code identifiers. Filename token weighting helps when
  questions mention a component or file.
- **Separate chunking strategies:** AST-based extraction is used for Python
  definitions, while Markdown and text use paragraph-aware windows.
- **Local generation:** Qwen 0.6B can run locally on CPU and avoids a remote
  inference dependency. The prompt directs the model to answer from the
  retrieved passages and say when evidence is insufficient.
- **Pydantic data models:** stage boundaries use validated models so search
  and answer JSON follow a consistent structure.
- **Persistent index:** BM25 and source metadata are saved separately under
  `data/processed/`, allowing searches to reuse the generated index.

## Challenges faced

- **Questions use different wording from source code.** BM25 relies on
  lexical overlap, so token normalization and filename weighting help with
  identifiers but do not solve every paraphrase.
- **Code and prose have different structure.** Separate chunkers preserve
  useful Python definitions and Markdown paragraph boundaries, but the
  current Python chunker still misses some module-level statements.
- **Recall depends on exact source locations.** The result must preserve the
  corpus-relative file path and a span that overlaps the reference; a correct
  answer from a different file does not count.
- **Small-model limitations.** Qwen 0.6B can produce incomplete answers even
  when retrieval is useful, so generation quality depends on selecting
  relevant context and keeping the answer grounded.

## Output format

Search commands return `StudentSearchResults`:

- `search_results`: question IDs, questions, and lists of `retrieved_sources`
- `k`: requested number of results

Answer commands return `StudentSearchResultsAndAnswer`. Each result also
contains an `answer`. Every source location contains a corpus-relative
`file_path` and the first and last character indices of the retrieved passage,
for example:

```json
{
  "file_path": "data/raw/vllm-0.10.1/docs/features/lora.md",
  "first_character_index": 5021,
  "last_character_index": 5201
}
```

## Project layout

```text
.
├── src/                 # CLI, chunking, retrieval, answering, data models
├── data/
│   ├── raw/             # vLLM source corpus
│   ├── datasets/        # answered and unanswered question datasets
│   ├── processed/       # generated BM25 index and chunk metadata
│   └── output/          # generated search and answer JSON
├── pyproject.toml       # project and dependency configuration
├── uv.lock              # locked dependencies
├── Makefile             # common development commands
└── README.md
```

The corpus, datasets, processed index, model weights, and generated outputs
are local evaluation data and should not be committed as project artifacts.

## Resources

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) — Lewis et al., foundational RAG paper.
- [BM25S](https://github.com/xhluca/bm25s) — BM25 implementation used by this project.
- [Python `ast` documentation](https://docs.python.org/3/library/ast.html) — syntax-tree parsing used by the Python chunker.
- [Pydantic documentation](https://docs.pydantic.dev/) — data validation models.
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/) — tokenizer and text-generation pipeline.
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B) — default generation model.
- [Python Fire](https://github.com/google/python-fire) — CLI command exposure.
- [uv documentation](https://docs.astral.sh/uv/) — dependency and environment management.
- [vLLM documentation](https://docs.vllm.ai/) — documentation in the indexed corpus.

AI use for this project is described in the separate [AI usage](#ai-usage)
section below.

## AI usage

AI assistance was used to understand the assignment requirements, discuss
implementation behavior and debugging, review the project, and help draft
this README. Project behavior and reported measurements were checked against
the repository and evaluator output. The student is responsible for
understanding, validating, and taking responsibility for the submitted work.
