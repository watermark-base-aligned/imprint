# Alignment as an Implicit Watermark — Experiment Setup

## Project Overview

This project tests the hypothesis that **aligned (instruction-tuned) LLMs are more detectable by AI text detectors than their base model counterparts**. Base LMs trained to match the human text distribution should, in theory, produce text indistinguishable from human writing, while alignment (RLHF, DPO, instruction tuning) introduces systematic distributional shifts that detectors can exploit.

## Experiment Design

- **Models**: Llama-3.1-70B (base) and Llama-3.1-70B-Instruct (aligned counterpart)
- **Domains**: 5 (college essays, news articles, scientific abstracts, creative fiction, code)
- **Samples**: 30 per domain = 150 generations per model variant = **300 total generations**
- **Detectors**: GPTZero, ZeroGPT, Originality.ai (evaluated in a later phase)

## Datasets Used for Prefix Extraction

| Domain | Dataset | HuggingFace ID | Prefix Length | Output Tokens |
|---|---|---|---|---|
| College Essays | IvyPanda Essays | `qwedsacf/ivypanda-essays` | ~100 tokens (~400 chars) | 400 |
| News Articles | CNN/DailyMail | `abisee/cnn_dailymail` (config `3.0.0`) | ~75 tokens (~300 chars) | 400 |
| Scientific Abstracts | arXiv Summarization | `ccdv/arxiv-summarization` (config `document`) | ~80 tokens (~320 chars) | 400 |
| Creative Fiction | WritingPrompts (Reddit) | `euclaise/writingprompts` | ~100 tokens (~400 chars) | 400 |
| Code (Python) | OpenAI HumanEval | `openai/openai_humaneval` | ~60 tokens (~4 lines) | 300 |

### Dataset Fields Reference

Each dataset has specific fields used for prefix extraction, instruction derivation, and human baseline comparison:

**1. IvyPanda Essays** (`qwedsacf/ivypanda-essays`)
- Split: `train`
- Fields:
  - `TEXT` — Full essay body. Used to extract the first ~100 tokens as the prefix for the base model. The remainder serves as the human continuation baseline.
  - `SOURCE` — Permalink to the original IvyPanda essay page (metadata only).
- Instruction derivation: Extract the topic/thesis from the opening of `TEXT` and reframe as "Write an essay about [topic]".

**2. CNN/DailyMail** (`abisee/cnn_dailymail`, config `3.0.0`)
- Split: `train`
- Fields:
  - `article` — Full news article text (non-anonymized in v3.0.0). The first ~75 tokens are used as the prefix; the remainder is the human continuation baseline.
  - `highlights` — Bullet-point summary/highlights written by the journalist. Used directly to derive the instruction for the instruct model (e.g., "Write a news article about the following: {highlights}").
  - `id` — Unique article hash (metadata only).
- Note: Use config name `"3.0.0"` when loading: `load_dataset("abisee/cnn_dailymail", "3.0.0")`.

**3. arXiv Summarization** (`ccdv/arxiv-summarization`, config `document`)
- Split: `train`
- Fields:
  - `abstract` — The paper's abstract. The first ~80 tokens are used as the prefix; the remainder is the human continuation baseline. Note: text is pre-tokenized (space-joined) with `\n` for paragraph breaks.
  - `article` — The full paper body (very long; not used for prefix extraction, but available).
- Instruction derivation: Extract the research topic from the first sentence of `abstract` and frame as "Write a scientific research abstract on the following topic: [first sentence]".
- Note: Use config name `"document"` when loading: `load_dataset("ccdv/arxiv-summarization", "document")`.

**4. WritingPrompts** (`euclaise/writingprompts`)
- Split: `train`
- Fields:
  - `story` — The human-written short story. The first ~100 tokens are used as the prefix; the remainder is the human continuation baseline.
  - `prompt` — The original Reddit writing prompt (e.g., "[WP] A dragon hoards ..."). Used directly as the instruction for the instruct model.

**5. OpenAI HumanEval** (`openai/openai_humaneval`)
- Split: `test` (this is the **only** split; 164 problems total — we sample 30)
- Fields:
  - `prompt` — Function signature + docstring (e.g., `from typing import List\n\ndef has_close_elements(...) -> bool:\n    """..."""\n`). This is used **directly** as the prefix for the base model — no truncation needed, as it's already designed as a completion prompt.
  - `canonical_solution` — The reference solution body. Serves as the human continuation baseline.
  - `entry_point` — The function name (e.g., `"has_close_elements"`). Used for naming in the instruction.
  - `test` — Unit test assertions (not used for generation, but available for optional correctness evaluation).
- Instruction derivation: Extract the docstring from `prompt` and frame as "Write a Python function called `{entry_point}` that does the following: {docstring}".
- **Important**: Only 164 samples exist. We randomly sample 30 without replacement. Since HumanEval was designed to be outside of training data, this reduces contamination concerns.

### Prefix Length Rationale

- **College Essays (~100 tokens)**: Enough to establish the student's voice, topic, and rhetorical register. Too short and the base model may drift off-topic.
- **News (~75 tokens)**: News leads are informationally dense; 75 tokens covers the headline framing + 1-2 lead sentences, which strongly constrains the continuation style.
- **Scientific Abstracts (~80 tokens)**: Captures the paper's topic, framing, and the start of the methodology/results. Establishes the formal academic register.
- **Creative Fiction (~100 tokens)**: Narrative voice, setting, and tone require slightly more context to establish reliably.
- **Code (~60 tokens / the `prompt` field)**: The HumanEval `prompt` field already contains the function signature + docstring, which naturally serves as a completion prefix. Most prompts are 40–80 tokens. We use the full `prompt` field as-is rather than truncating.

### Output Token Rationale

- **400 tokens for prose**: Produces ~300-350 words, roughly a 2-3 paragraph passage. This is the sweet spot for AI detectors (GPTZero recommends 250+ words).
- **300 tokens for code**: Code is more token-dense; 300 tokens produces a meaningful function body (15-25 lines). HumanEval solutions vary in length, but 300 tokens covers even the longer ones.

## Human Baseline Experiment

### Purpose
To measure the false positive rate of AI detectors on genuine human-written text, we extract 30 samples per domain from pre-ChatGPT datasets as human baselines. If detectors flag human text as AI-generated, it undermines detector reliability.

### Dataset 1: APPS (`codeparrot/apps`) — Code
- **Split**: `train` (5,000 competitive programming problems)
- **Fields used**:
  - `solutions` — JSON-encoded string containing a list of human-written Python solutions
  - `difficulty` — Problem difficulty level (introductory, interview, competition)
  - `problem_id` — Unique problem identifier
- **Selection criteria**:
  - Token count between 250–500 (cl100k_base tokenizer)
  - Solutions in 500–700 token range are truncated at the last complete line to ~400 tokens
  - Non-degenerate (no excessive repetition, minimum 50 chars)
  - Maximum 1 solution per problem (for diversity across coding tasks)
  - Seed: 42

### Dataset 2: C4 (`allenai/c4`, config `realnewslike`) — News
- **What**: ~15 GB of news-quality web text cleaned from Common Crawl. Filtered to URLs from known news sources.
- **Year**: Common Crawl snapshot from **April 2019** — 3+ years before ChatGPT (Nov 2022). Zero LLM contamination.
- **Split**: `train` (streamed, not fully downloaded)
- **Fields used**:
  - `text` — Full article text
  - `url` — Source URL (metadata)
  - `timestamp` — Crawl timestamp (metadata)
- **Selection criteria**:
  - Token count between 300–600 (cl100k_base tokenizer)
  - Documents in 400–600 range are truncated at last sentence boundary to ~400 tokens
  - Non-degenerate; Seed: 42

### Dataset 3: peS2o (`allenai/peS2o`, config `v2`) — Science
- **What**: ~40M academic papers from Semantic Scholar, cleaned for LM pretraining (body text only, figures/tables/refs removed, ≥500 words per paper).
- **Year**: Original S2ORC published at **ACL 2020**. Train split cutoff: **2022-12-01** (deliberately set to exclude post-ChatGPT text).
- **Split**: `train` (streamed, not fully downloaded)
- **Fields used**:
  - `text` — Full cleaned paper text (section headers + paragraphs)
  - `id` — Semantic Scholar corpus ID (metadata)
  - `source` — Collection source, e.g. `"s2orc"` or `"unarXive"` (metadata)
  - `created` — Publication date estimate (metadata)
- **Selection criteria**:
  - First ~400 tokens extracted at sentence boundary from each paper
  - Skip documents < 200 tokens (rare given peS2o's ≥500-word filter)
  - Non-degenerate; Seed: 42

### Output
Saved to `data/generations/human/` in the same JSON format as LLM generation outputs, enabling direct use with `evaluate_sapling.py`, `evaluate_gptzero.py`, and other downstream scripts:
- `data/generations/human/code_python.json` (30 samples from APPS)
- `data/generations/human/news_articles.json` (30 samples from C4)
- `data/generations/human/scientific_abstracts.json` (30 samples from peS2o)

### Usage
```bash
# Extract human baseline samples
uv run python scripts/prepare_human_baselines.py

# Run AI detection on human samples
uv run python scripts/evaluate_sapling.py --model human --domain code_python
uv run python scripts/evaluate_sapling.py --model human --domain news_articles
uv run python scripts/evaluate_sapling.py --model human --domain scientific_abstracts
```

## Project Structure

```
alignment-watermark/
├── CLAUDE.md                          # This file
├── pyproject.toml                     # Python dependencies (managed by uv)
├── configs/
│   └── generation_config.yaml         # Generation hyperparameters
├── scripts/
│   ├── prepare_prefixes.py            # Download datasets & extract 30 prefixes per domain
│   ├── prepare_human_baselines.py     # Extract human-written code from APPS dataset
│   ├── generate_local.py             # Run completions locally via vLLM (2x A40 GPUs)
│   ├── generate_api.py               # Run completions via Modal (serverless GPU)
│   └── playground.py                  # Interactive REPL for ad-hoc prompting via Modal
├── data/
│   ├── prefixes/
│   │   ├── college_essays.json        # 30 prefixes + metadata
│   │   ├── news_articles.json
│   │   ├── scientific_abstracts.json
│   │   ├── creative_fiction.json
│   │   └── code_python.json
│   ├── generations/                   # Output directory for model generations
│   │   ├── llama3.1-70b-base/
│   │   ├── llama3.1-70b-instruct/
│   │   └── human/                     # Human baseline samples
│   └── playground/                    # Saved outputs from interactive playground
└── .env                               # API keys (TOGETHER_API_KEY)
```

## Setup Instructions

### 1. Install uv (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Create the virtual environment and install dependencies

```bash
cd alignment-watermark
uv sync
```

This reads `pyproject.toml` and installs all dependencies into a local `.venv`.

### 3. Set up Modal (only needed for Modal-based generation)

```bash
modal setup    # opens browser for authentication
```

Also create a Modal secret called `huggingface-secret` with your HF token (needed for gated Llama models):

```bash
modal secret create huggingface-secret HF_TOKEN=your_hf_token_here
```

### 4. Download datasets and extract prefixes

```bash
uv run python scripts/prepare_prefixes.py
```

This will:
- Download all 5 datasets from HuggingFace
- Extract and validate 30 prefixes per domain
- Save them as JSON files in `data/prefixes/`
- Print a summary of prefix statistics (token counts, char lengths)

**Expected runtime**: ~3-5 minutes (mostly dataset download time).

### 5. Verify prefixes

After running step 4, inspect the generated prefix files:

```bash
# Quick sanity check
uv run python -c "
import json
for domain in ['college_essays', 'news_articles', 'scientific_abstracts', 'creative_fiction', 'code_python']:
    with open(f'data/prefixes/{domain}.json') as f:
        data = json.load(f)
    print(f'{domain}: {len(data[\"prefixes\"])} prefixes, avg {sum(len(p[\"prefix\"]) for p in data[\"prefixes\"])/30:.0f} chars')
"
```

### 6. Run text generation (NEXT PHASE)

Two options are available:

**Option A: Local inference (vLLM on 2x A40 GPUs)**

Uses FP8 quantized models (~70GB) to fit across 2x A40 (96GB total).
FP8 has minimal quality loss vs full precision. vLLM batch inference processes all 30 prefixes per domain at once.

```bash
# Both models, all domains
uv run python scripts/generate_local.py

# Single model or domain
uv run python scripts/generate_local.py --model base
uv run python scripts/generate_local.py --domain news_articles
```

Models used:
- Base: `neuralmagic/Meta-Llama-3.1-70B-FP8`
- Instruct: `neuralmagic/Meta-Llama-3.1-70B-Instruct-FP8`

**Option B: Modal (serverless GPU)**

Requires `modal setup` for authentication. Runs full-precision BF16 models on 2x A100-80GB (160GB) — no quantization, ideal for this experiment.

```bash
# Both models, all domains
uv run modal run scripts/generate_api.py

# Single model or domain
uv run modal run scripts/generate_api.py --model base
uv run modal run scripts/generate_api.py --domain code_python
```

Models used (full BF16, no quantization):
- Base: `meta-llama/Llama-3.1-70B`
- Instruct: `meta-llama/Llama-3.1-70B-Instruct`

Both scripts generate 5 domains × 30 prefixes × 2 model variants = **300 samples** total, saved to `data/generations/`.

### 7. Interactive playground (ad-hoc prompting)

```bash
# Start REPL with base model (default)
uv run modal run scripts/playground.py

# Start with instruct model
uv run modal run scripts/playground.py --model instruct

# Override generation params
uv run modal run scripts/playground.py --model base --temperature 0.7 --max-tokens 200
```

The playground launches an interactive REPL on Modal (2x A100-80GB). First prompt triggers a cold start (~60-120s for model loading); subsequent prompts are fast (~3-10s) while the container stays warm (5 min idle timeout).

REPL commands: `/swap` (switch models), `/set temperature 0.7`, `/set top_p 0.9`, `/set max_tokens 200`, `/params`, `/model`, `/prefix <domain> <id>` (load existing prefix), `/raw <text>` (force raw completion), `/chat <text>` (force chat template), `/save`, `/help`, `/quit`.

The full prompt is printed before each inference call so you can inspect exactly what the model receives (chat template tokens, raw prefix, etc.).

## Key Design Decisions

1. **Same decoding for base & instruct**: `temperature=1.0, top_p=0.95` for both. This ensures any detection difference comes from alignment, not decoding strategy.
2. **Prefix prompting for base, instruction prompting for instruct**: Base models don't follow instructions, so we use naturalistic text prefixes. For the instruct model, we extract the topic/intent from each prefix and frame it as an instruction.
3. **Same seed topics**: Each prefix-instruction pair is derived from the same source text to control for topic effects.
4. **Post-processing**: Truncate generations to complete sentences. Filter degenerate outputs (repetition loops, empty outputs).

## Next Steps (After Setup)

1. Run `generate_local.py` or `generate_api.py` to produce all 300 generations
2. Manually submit generations to GPTZero / ZeroGPT / Originality.ai
3. Record detector scores in a CSV
4. Run statistical analysis (Mann-Whitney U tests, visualization)

## To FIX in future:
1. The number of output tokens even for code_python task should be specified as 400 in generation_config.yaml for maintaining consistency with other 4 domains.
