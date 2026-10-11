# EnSIMem Reproduction Guide

This release contains two independent EnSIMem evaluation pipelines:

- `LoCoMo_ori/`: complete LoCoMo inference and evaluation pipeline.
- `LongMemEval_ori/`: complete LongMemEval inference and evaluation pipeline.

Both pipelines run memory construction, query planning, retrieval, fast
CrossEncoder reranking, source-grounded answer generation, and evaluation. The
benchmark datasets are not redistributed and must be downloaded separately.

## Repository layout

Place the two directories next to this file:

```text
EnSIMem/
  EnSIMem_REPRODUCTION_README.md
  LoCoMo_ori/
  LongMemEval_ori/
```

Each directory is self-contained and has its own `README.md`,
`requirements.txt`, and `environment.yml`. The commands below assume this
layout but may be adapted to other absolute paths.

## Shared requirements

- Python 3.10
- An OpenAI API key with access to `gpt-4.1-mini` and `gpt-4o-mini`
- Internet access on the first run to download:
  - `sentence-transformers/all-MiniLM-L6-v2`
  - `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Sufficient disk space for per-query checkpoints and embedding files

Configure OpenAI access before running either benchmark:

```bash
export OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
export OPENAI_BASE_URL="https://api.openai.com/v1"
```

Use a new output directory whenever a model, prompt, retrieval setting, or
dependency version changes. Reusing the same output directory resumes its
existing checkpoints.

## LoCoMo

### Dataset

Download the official LoCoMo dataset and place it at:

```text
LoCoMo_ori/data/locomo10.json
```

### Environment

```bash
cd /path/to/EnSIMem/LoCoMo_ori
conda env create -f environment.yml
conda activate ensimem-locomo
```

### Run every conversation and every query

```bash
export ROOT="/path/to/EnSIMem/LoCoMo_ori"
export PYTHON_BIN="$(command -v python)"
export RUN_ROOT="$ROOT/runs/ensimem_full"

mkdir -p "$RUN_ROOT"

"$PYTHON_BIN" -u "$ROOT/00_run_remaining_conversations.py" \
  --steps "$ROOT" \
  --locomo "$ROOT/data/locomo10.json" \
  --output-root "$RUN_ROOT" \
  --conversation-ids "" \
  --exclude-conversation-ids "" \
  --run-suffix "ensimem_multiview_reader_v2" \
  --python "$PYTHON_BIN" \
  --judge-script "$ROOT/08_memora_llm_judge.py" \
  --step2-provider openai \
  --openai-base-url "$OPENAI_BASE_URL" \
  --openai-model "gpt-4.1-mini" \
  --generation-style ensimem \
  --generation-rerank-top-k 20 \
  --generation-cross-encoder-model \
    "cross-encoder/ms-marco-MiniLM-L-6-v2" \
  --generation-cross-encoder-batch-size 128 \
  --generation-rerank-device cpu \
  --judge-model "gpt-4o-mini" \
  --embedding-model "sentence-transformers/all-MiniLM-L6-v2" \
  --embedding-device cpu \
  --embedding-batch-size 256 \
  --embedding-max-length 256 \
  --step2-batch-size 4 \
  --step3-batch-size 8 \
  --timeout 900 \
  --retries 3 \
  --fail-fast
```

Empty include and exclude lists cause the runner to discover and process all
ten conversations. Every QA item in every conversation is processed. Category
5 predictions are retained, while the Memora-compatible reported evaluation
excludes Category 5.

Aggregate the ten conversation results:

```bash
"$PYTHON_BIN" "$ROOT/aggregate_locomo_results.py" \
  --run-root "$RUN_ROOT" \
  --judge-filename \
    "08_memora_judge_ensimem_multiview_reader_v2.json" \
  --expected-conversations 10
```

The aggregate is saved to:

```text
$RUN_ROOT/00_locomo_aggregate.json
```

## LongMemEval

### Dataset

Download the official LongMemEval-S cleaned dataset and place it at:

```text
LongMemEval_ori/data/longmemeval_s_cleaned.json
```

### Environment

```bash
cd /path/to/EnSIMem/LongMemEval_ori
conda env create -f environment.yml
conda activate ensimem-longmemeval
```

### Step-2 model service

The reported configuration uses Qwen3-32B for theme partitioning through a
separately managed OpenAI-compatible vLLM endpoint. The command below assumes:

```text
endpoint: http://127.0.0.1:8000/v1
served model name: qwen3-32B
```

Start that service before the benchmark. The vLLM installation is intentionally
separate from `requirements.txt`, because the correct PyTorch/CUDA build is
host-dependent.

### Run every query

```bash
export ROOT="/path/to/EnSIMem/LongMemEval_ori"
cd "$ROOT"

python -u run_longmemeval.py \
  --dataset data/longmemeval_s_cleaned.json \
  --original-dir . \
  --output-dir runs/full_run \
  --provider vllm \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen3-32B \
  --gpt-base-url "$OPENAI_BASE_URL" \
  --gpt-api-key "$OPENAI_API_KEY" \
  --gpt-model gpt-4.1-mini \
  --judge-base-url "$OPENAI_BASE_URL" \
  --judge-api-key "$OPENAI_API_KEY" \
  --judge-model gpt-4o-mini \
  --embedding-model sentence-transformers/all-MiniLM-L6-v2 \
  --embedding-device cpu \
  --embedding-batch-size 256 \
  --generation-mode ensimem-hybrid \
  --retrieval-rerank-top-k 20 \
  --rerank-cross-encoder-model \
    cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --rerank-cross-encoder-batch-size 64 \
  --rerank-device cpu \
  --max-reasoning-episodes 20
```

Omitting `--start`, `--limit`, `--per-category`, `--question-type`, and
`--exclude-question-id` processes every dataset item, including abstention
items. The final summary is written automatically to:

```text
runs/full_run/07_results_and_context_summary.json
```

## Resuming runs

Both runners are checkpointed. After an interruption, rerun the same command
with the same output directory. Completed work is reused automatically.

For LongMemEval only:

- `--answer-only` reuses Steps 1-5 and reruns generation and evaluation.
- `--retrieve-answer-only` reuses Steps 1-4 and reruns retrieval, generation,
  and evaluation.

## Gold-label isolation

Gold answers are not used by memory construction, planning, retrieval,
reranking, or generation. LoCoMo stores gold labels in a separate Step-1 file
that is opened only by the scoring programs. LongMemEval adapts a source-only
view for Steps 1-6 and attaches gold labels only during Step 7 evaluation.

## Reproducibility note

Model names, reranker settings, prompts, and dependency versions should remain
unchanged when reproducing the documented configuration. API-backed language
models and LLM judges may still exhibit small run-to-run variation, so exact
bit-for-bit predictions are not guaranteed.

For implementation details, output schemas, partial-run options, and category
definitions, consult the `README.md` inside the corresponding benchmark
directory.
