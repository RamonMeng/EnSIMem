# EnSIMem on LongMemEval

This directory contains the complete EnSIMem inference and evaluation pipeline
for LongMemEval. The main runner processes each query through preparation,
memory construction, query planning, retrieval, reranking, generation, and
evaluation.

## 1. Create the environment

The reference environment uses Python 3.10.

CPU installation:

```bash
conda env create -f environment.yml
conda activate ensimem-longmemeval
```

CUDA installation:

```bash
conda create -n ensimem-longmemeval python=3.10 pip -y
conda activate ensimem-longmemeval
# Install the PyTorch build appropriate for the machine's CUDA driver first.
pip install -r requirements.txt
```

The first run downloads these public models unless they are already cached:

- `sentence-transformers/all-MiniLM-L6-v2`
- `cross-encoder/ms-marco-MiniLM-L-6-v2`

## 2. Download the dataset

Download the official LongMemEval `longmemeval_s_cleaned.json` file. It is not
included in this directory. One possible layout is:

```text
project/
  LongMemEval_ori/
  data/
    longmemeval_s_cleaned.json
```

The dataset may be stored anywhere as long as its path is supplied through
`--dataset`.

## 3. Configure model access

The pipeline uses the following model configuration:

- Step 2: Qwen3-32B through a local OpenAI-compatible vLLM endpoint
- Steps 3--6: `gpt-4.1-mini`
- Step 7: `gpt-4o-mini`
- Dense retrieval: `sentence-transformers/all-MiniLM-L6-v2`
- Fast reranking: `cross-encoder/ms-marco-MiniLM-L-6-v2`

Export the OpenAI API key:

```bash
export OPENAI_API_KEY="YOUR_KEY"
```

Start the Qwen3-32B vLLM service separately. The command below expects its
OpenAI-compatible endpoint at `http://127.0.0.1:8000/v1`. Change `--base-url`
and `--model` if the server uses different values.

## 4. Run the complete pipeline

From `LongMemEval_ori/`, run:

```bash
python -u run_longmemeval.py \
  --dataset data/longmemeval_s_cleaned.json \
  --original-dir . \
  --output-dir runs/full_run \
  --provider vllm \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen3-32B \
  --gpt-base-url https://api.openai.com/v1 \
  --gpt-api-key "$OPENAI_API_KEY" \
  --gpt-model gpt-4.1-mini \
  --judge-base-url https://api.openai.com/v1 \
  --judge-api-key "$OPENAI_API_KEY" \
  --judge-model gpt-4o-mini \
  --embedding-model sentence-transformers/all-MiniLM-L6-v2 \
  --embedding-device cpu \
  --embedding-batch-size 256 \
  --generation-mode ensimem-hybrid \
  --retrieval-rerank-top-k 20 \
  --rerank-cross-encoder-model cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --rerank-cross-encoder-batch-size 64 \
  --rerank-device cpu \
  --max-reasoning-episodes 20
```

This command processes every item in `longmemeval_s_cleaned.json`, including
the abstention items. Do not add `--start`, `--limit`, `--per-category`,
`--question-type`, or `--exclude-question-id` when running the complete
dataset. The final all-query summary is written automatically after the run.

Step 2 expects a separately managed OpenAI-compatible endpoint serving a model
whose API model name is `qwen3-32B`. The local vLLM server is intentionally not
installed by `requirements.txt`, because its PyTorch/CUDA installation depends
on the host hardware. If a different endpoint or served model name is used,
change `--base-url` and `--model` together.

The main runner executes the following steps for every query.

### Step 1: prepare sessions

`longmemeval_adapter.py` and `01_prepare_longmemeval.py` convert the released
LongMemEval representation into the session format used by EnSIMem.

Outputs: `01_sessions.json`, `01_questions.json`, and
`01_longmemeval_metadata.json`.

### Step 2: partition theme-coherent episodes

`02_partition_theme_episodes.py` partitions each source session into contiguous
theme-coherent episodes using the Step-2 model endpoint.

Output: `02_theme_episodes.json`.

### Step 3: build the entity-property index

`03_build_entity_index.py` extracts entity-property records from the episodes.
The retrieval modules create or reuse the dense embedding artifacts.

Outputs: `03_entity_index.json`, `03_entity_index_embeddings.npz`, and
`03_entity_index_embeddings_meta.json`.

### Step 4: plan query hops

`04_plan_query_hops.py` converts the question into an evidence-seeking query-hop
plan.

Output: `04_query_hop_plan.json`.

### Step 5: retrieve evidence

`05_retrieve_hops.py` and `longmemeval_retrieval.py` perform structured,
lexical, and dense retrieval over the memory index.

Output: `05_retrieval.json`.

### Step 5b: rerank the retrieved episodes

`longmemeval_reranker.py` applies the fast cross-encoder reranker and selects
the configured Top-K episodes for answer generation.

Output: `05_reranking.json`.

### Step 6: generate the answer

`ensimem_generation.py` generates the answer from the question, public query
metadata, query plan, and reranked source episodes.

Outputs: `06_generation_trace.json` and `06_prediction.json`.

### Step 7: evaluate the prediction

`memora_evaluation.py` evaluates the completed prediction with the configured
judge model and writes `07_judge.json`.

## 5. Output layout

Per-query artifacts are stored under:

```text
runs/full_run/queries/<question_id>/
```

The runner also maintains:

```text
runs/full_run/predictions.jsonl
runs/full_run/predictions_with_metadata.json
runs/full_run/07_results_and_context_summary.json
runs/full_run/run_manifest.json
```

## 6. Resume an interrupted run

Run the same command again with the same `--output-dir`. Queries with completed
prediction artifacts are skipped automatically. Do not add `--force` when
resuming normally.

## 7. Useful execution options

Run a dataset slice by adding:

```bash
--start 0 --limit 20
```

Regenerate Step 6 and Step 7 while reusing existing Steps 1--5 by adding:

```bash
--answer-only
```

Rerun Steps 5--7 while reusing existing Steps 1--4 by adding:

```bash
--retrieve-answer-only
```

Display all options:

```bash
python run_longmemeval.py --help
```
