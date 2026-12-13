# Persian FAQ RAG

A Retrieval-Augmented Generation (RAG) system that answers Persian FAQ questions using only the retrieved FAQ entries, with **tracing and automatic evaluation** built in via [Langfuse](https://langfuse.com).

The project also documents a small chunking study: three strategies were compared on the same evaluation set, and the final version uses **one chunk per FAQ row** (question + answer).

## Features

- Persian FAQ question answering grounded in retrieved context (the model is instructed to say it has no information when the answer isn't in the context)
- Multilingual sentence embeddings + FAISS cosine-similarity search
- Row-based chunking that respects the embedding model's 128-token limit
- Full tracing of every request (retrieval step + generation step) in Langfuse
- Automatic evaluation with 5 metrics (1 retrieval metric without an LLM, 4 LLM-as-a-judge metrics)
- Reproducible experiments: every chunking strategy is a separate, comparable Langfuse run

## How it works

```mermaid
flowchart LR
    A[FAQ CSV] --> B[Clean + deduplicate]
    B --> C[Row chunking<br/>question + answer]
    C --> D[Multilingual MiniLM<br/>embeddings]
    D --> E[(FAISS index)]
    Q[User question] --> F[Embed query]
    F --> E
    E -->|top-5 chunks| G[Prompt + LLM via Groq]
    G --> H[Answer in Persian]
    E -.->|traced| L[Langfuse]
    G -.->|traced| L
```

| Component | Choice |
|---|---|
| Embedding model | `paraphrase-multilingual-MiniLM-L12-v2` (384-dim, runs locally) |
| Vector store | FAISS `IndexFlatIP` on normalized vectors (cosine similarity) |
| Generation model | `qwen/qwen3.8-27b` via the Groq OpenAI-compatible endpoint |
| Tracing / evaluation | Langfuse (`@observe` + `run_experiment`) |
| Judge model | `openai/gpt-oss-20b` via Groq |

## Project structure

```
.
├── main.py                  # RAG pipeline: chunking, embedding, FAISS, retrieval, generation
├── create_dataset.py        # builds the evaluation dataset "faq-eval" (25 random FAQ rows)
├── create_dataset_v2.py     # builds "faq-eval-v2" (same items, paraphrased questions)
├── run_eval.py              # runs a Langfuse experiment with 5 evaluators
├── requirements.txt
├── data/                    # not tracked by git; put faq_qa_pairs.csv here
└── faq.index                # generated FAISS index (rebuilt on every run)
```

## Getting started

### Prerequisites

- Python 3.12+
- A [Groq](https://console.groq.com) API key
- A [Langfuse](https://cloud.langfuse.com) project (public key, secret key)

### Installation

```bash
git clone https://github.com/ahoorazm/Naive-RAG.git
cd Naive-RAG
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Data

The dataset is not included in this repository. Place your FAQ file at `data/faq_qa_pairs.csv` with these columns:

| Column | Description |
|---|---|
| `question` | FAQ question (Persian) |
| `answer` | FAQ answer (Persian) |
| `category` | optional, not used by the pipeline |

### Environment variables

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_key
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Use the base URL of your Langfuse region (EU: `https://cloud.langfuse.com`, US: `https://us.cloud.langfuse.com`).

### Download the embedding model (once)

`main.py` loads the model with `local_files_only=True`, so it must be in the local cache before the first run:

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')"
```

(Or remove `local_files_only=True` in `main.py` to let it download automatically.)

## Usage

```bash
python main.py
```

This builds the index, saves it to `faq.index`, and answers the demo question at the bottom of `main.py`. To ask your own question, import `ask`:

```python
from main import ask
print(ask("شرکت‌های غیردانش‌بنیان از چه خدماتی می‌توانند استفاده کنند؟"))
```

Each call creates a trace in Langfuse with a `retriever` step and a generation step (input/output, tokens, latency).

## Chunking strategy

The embedding model sees at most **128 tokens**; longer text is silently truncated. The final strategy therefore works like this:

1. Each FAQ row becomes one chunk: `question` + `answer`.
2. The token length of each row is measured with the model's own tokenizer.
3. Rows that exceed the limit are split into 40-word windows (10-word overlap) and the question is prepended to every piece.

Result: **223 chunks from 132 rows** (after removing 2 duplicate answers), longest chunk 126 tokens, nothing truncated.

Preprocessing: the leading `پاسخ:` prefix is removed from answers, zero-width non-joiners are replaced with spaces, and rows with duplicate answers are dropped.

## Evaluation

### Datasets

| Dataset | Description |
|---|---|
| `faq-eval` | 25 random rows from the FAQ itself (`random_state=42`); each item has the question, the reference answer, and the source row id |
| `faq-eval-v2` | the same 25 items, but the questions are paraphrased by an LLM (different wording and tone) so they no longer match the indexed text word-for-word |

### Metrics

| Metric | What it measures | Scale |
|---|---|---|
| `retrieval_hit` | is the correct FAQ row among the top-5 results (no LLM needed) | 0 / 1 |
| `correctness` | agreement of the answer with the reference answer | 1–5 |
| `answer_relevance` | does the answer address the question (right or wrong) | 1–5 |
| `faithfulness` | is every claim supported by the retrieved context | 1–5 |
| `context_relevance` | how useful the retrieved chunks are for the question | 1–5 |

Retrieval metrics and generation metrics are kept separate on purpose, so you can tell whether a weak answer comes from retrieval or from the LLM.

### Running an evaluation

```bash
python create_dataset.py        # once
python create_dataset_v2.py     # once
python run_eval.py
```

Set a unique `run_name` in `run_eval.py` for every experiment (for example `row-chunking-k5-v2`), then compare runs in Langfuse under **Datasets → faq-eval-v2 → Runs**. Keep the judge model, generation model and dataset identical across runs you want to compare.

> The judge call sleeps between requests to stay under Groq's free-tier rate limits, so a full run takes a while.

## Experiments and results

Three chunking strategies were compared:

| Strategy | Description |
|---|---|
| Baseline | answer text only, 60-word chunks with 15-word overlap |
| Auto-merging | 30-word leaf chunks; if at least half of an answer's leaves are retrieved, the whole answer replaces them |
| **Row chunking (final)** | question + answer per chunk (split only when over 128 tokens) |

### Results on `faq-eval` (original questions)

| Strategy | retrieval_hit | correctness | answer_relevance | faithfulness | context_relevance |
|---|---|-------------|------------------|--------------|-------------------|
| Baseline | 0.68 | 3.52        | 3.88             | 4.84         | 3.84              |
| Auto-merging | 0.64 | 3.48        | 3.96             | 4.80         | 3.76              |
| Row chunking | **1.00** | **4.48**    | **4.76**         | 4.84         | **4.76**          |

### Results on `faq-eval-v2` (paraphrased questions)

| Strategy     | retrieval_hit | correctness | answer_relevance | faithfulness | context_relevance |
|--------------|---------------|-------------|------------------|--------------|-------------------|
| Auto-merging | 0.60          | 3.00        | 3.68             | 4.52         | 3.56              |
| Row chunking | 0.96          | 4.12        | 4.80             | 4.64         | 4.28              |

### Findings

- **Auto-merging did not help.** It runs after retrieval and cannot change which row is found; the 0.04 difference in `retrieval_hit` is a single item.
- **Faithfulness is ~4.84 everywhere**, so the model stays grounded in the context. The weak point of the baseline was retrieval, not generation.
- **Row chunking scored best, but `retrieval_hit = 1.00` is suspiciously perfect.** The `faq-eval` questions come straight from the FAQ and the question text is part of each chunk, so the query nearly matches the indexed text. Part of that gain is evaluation leakage. That is why `faq-eval-v2` exists, and it is the more trustworthy comparison.

### Branches

| Branch | Purpose |
|---|---|
| `main` | final version (row chunking) |
| `backup-main-before-row-chunking` | baseline with Langfuse tracing |
| `auto-merging-retrieval` | auto-merging experiment |
| `automerging-rowchk` | auto-merging with the v2 dataset and fixed-size chunking |
| `row_chunking` | row-chunking development branch |

## Limitations and future work

- LLM judges are noisy and can be biased; a stronger, independent judge would be better.
- Out-of-scope questions are not evaluated yet, so the "I have no information" behavior is untested.
- Ideas: reranker, hybrid BM25 + vector search, a larger evaluation set, repeated runs per experiment.
