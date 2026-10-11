# EnSIMem LoCoMo Reproduction

This directory contains the complete EnSIMem LoCoMo pipeline used for the reported experiment:

1. prepare all conversation sessions and isolate gold labels;
2. partition sessions into theme-coherent episodes;
3. build the entity-property index;
4. plan query hops;
5. retrieve episodes with structured, lexical, and multi-view dense retrieval;
6. rerank to the Top-20 episodes and generate an answer with the EnSIMem two-pass reader;
7. score predictions and run the Memora-compatible LLM judge;
8. aggregate results across all ten LoCoMo conversations.

Gold answers and gold evidence are written by Step 1 but are not opened by Steps 2-6. They are attached only during evaluation.

## 1. Obtain the dataset

Download the official LoCoMo dataset and place `locomo10.json` here:

```text
LoCoMo_ori/
  data/
    locomo10.json
```

The code does not modify the source dataset.

## 2. Create the environment

The supplied environment is a CPU-compatible reference configuration:

```bash
cd /path/to/LoCoMo_ori
conda env create -f environment.yml
conda activate ensimem-locomo
```

Alternatively, install an appropriate PyTorch build for the machine and then run:

```bash
python -m pip install -r requirements.txt
```

The first run downloads these public Sentence Transformers models:

```text
sentence-transformers/all-MiniLM-L6-v2
cross-encoder/ms-marco-MiniLM-L-6-v2
```

## 3. Configure OpenAI access

```bash
export OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
export OPENAI_BASE_URL="https://api.openai.com/v1"
```

## 4. Run all ten conversations from scratch

Use a fresh output directory. The command below reproduces the experiment configuration with GPT-4.1 mini for Steps 2-6, GPT-4o mini for evaluation, multi-view dense retrieval with a budget of 20, and the EnSIMem CrossEncoder Top-20 reader.

```bash
export ROOT="/path/to/LoCoMo_ori"
export PYTHON_BIN="$(command -v python)"
export RUN_ROOT="$ROOT/runs/ensimem_multiview_reader_v2"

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
  --generation-cross-encoder-model "cross-encoder/ms-marco-MiniLM-L-6-v2" \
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

The retrieval runner passes `--dense-fallback-top-k 20` internally. Generation uses the fast CrossEncoder reranker and supplies the selected Top-20 episodes to the two-pass EnSIMem reader.

An empty `--conversation-ids` value and an empty
`--exclude-conversation-ids` value select all ten conversations discovered in
`locomo10.json`. The runner passes zero limits to Step 1, so every QA item in
each selected conversation is processed. Category 5 items are generated and
stored, but the Memora-compatible reported evaluation excludes Category 5 by
protocol.

Each conversation is checkpointed independently. Re-running the same command resumes completed stages. To start a genuinely fresh experiment, choose a new `RUN_ROOT` rather than mixing checkpoints from different configurations.

## 5. Aggregate the ten conversation scores

```bash
"$PYTHON_BIN" "$ROOT/aggregate_locomo_results.py" \
  --run-root "$RUN_ROOT" \
  --judge-filename "08_memora_judge_ensimem_multiview_reader_v2.json" \
  --expected-conversations 10
```

The command prints each conversation, the overall score, and the four LoCoMo categories. It also saves:

```text
$RUN_ROOT/00_locomo_aggregate.json
```

LoCoMo category IDs follow the dataset mapping:

- Category 1: Multi-Hop
- Category 2: Temporal
- Category 3: Open-Domain
- Category 4: Single-Hop
- Category 5: Adversarial and excluded by the evaluation protocol

## 6. Important reproducibility details

- Use a fresh output directory whenever a model, prompt, retrieval setting, or dependency changes.
- Keep the embedding and CrossEncoder model names unchanged for the reported configuration.
- The OpenAI calls use temperature 0. The API and LLM judge can still exhibit small run-to-run variation, so exact bit-for-bit predictions are not guaranteed.
- The run summary is saved as `00_remaining_conversations_summary.json`; the aggregate script produces the final ten-conversation summary.
