"""
Extract human-written text samples for use as a human baseline in AI
detection experiments.

Supported baselines:
  - code_python:          Python solutions from codeparrot/apps
  - news_articles:        News-like web text from allenai/c4 (realnewslike)
  - scientific_abstracts: Academic papers from allenai/peS2o (v2)

All outputs are saved in the same JSON format used by generate_local.py /
generate_api.py so they can be fed directly into evaluate_sapling.py and
other downstream scripts.

Usage:
    uv run python scripts/prepare_human_baselines.py
"""

import json
import random
import re
from pathlib import Path

import tiktoken
from datasets import load_dataset

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
NUM_SAMPLES = 30
MIN_TOKENS = 250
MAX_TOKENS = 400
TRUNCATION_TARGET = 300  # If solution is 500-700 tokens, truncate to this

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "generations" / "human"

DATASET_ID = "codeparrot/apps"

# ---------------------------------------------------------------------------
# Token counting (same tokenizer as prepare_prefixes.py)
# ---------------------------------------------------------------------------
_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens using cl100k_base."""
    return len(_enc.encode(text))


# ---------------------------------------------------------------------------
# Solution processing
# ---------------------------------------------------------------------------
def parse_solutions(solutions_field: str) -> list[str]:
    """Parse the JSON-encoded solutions string into a list of solution strings.

    The `solutions` field in codeparrot/apps is a JSON string that decodes
    to a list of strings. Some entries may have empty or malformed solutions.
    """
    if not solutions_field:
        return []
    try:
        solutions = json.loads(solutions_field)
        if isinstance(solutions, list):
            return [s for s in solutions if isinstance(s, str) and s.strip()]
        return []
    except (json.JSONDecodeError, TypeError):
        return []


def truncate_code_to_tokens(code: str, max_tokens: int) -> str:
    """Truncate code to max_tokens, ending at the last complete line."""
    tokens = _enc.encode(code)
    if len(tokens) <= max_tokens:
        return code

    truncated = _enc.decode(tokens[:max_tokens])
    # Find the last newline to avoid breaking mid-line
    last_newline = truncated.rfind("\n")
    if last_newline > 0:
        return truncated[:last_newline]
    return truncated


def truncate_prose_at_sentence(text: str, max_tokens: int) -> str:
    """Truncate prose to max_tokens, ending at the last sentence boundary.

    Looks for the last '.', '!', or '?' followed by whitespace or end-of-string
    within the token budget.  Falls back to the raw token boundary if no
    sentence-ending punctuation is found.
    """
    tokens = _enc.encode(text)
    if len(tokens) <= max_tokens:
        return text

    truncated = _enc.decode(tokens[:max_tokens])
    # Match last sentence-ending punctuation followed by whitespace or EOS
    match = list(re.finditer(r'[.!?](?:\s|$)', truncated))
    if match:
        end = match[-1].start() + 1  # include the punctuation character
        return truncated[:end].strip()
    # Fallback: cut at last whitespace to avoid mid-word break
    last_space = truncated.rfind(" ")
    if last_space > 0:
        return truncated[:last_space].strip()
    return truncated.strip()


def is_degenerate(text: str) -> bool:
    """Check if code is degenerate (too short or excessive repetition)."""
    if len(text.strip()) < 50:
        return True
    # Check for excessive repetition: same 20-char substring appearing 5+ times
    for i in range(len(text) - 20):
        substr = text[i : i + 20]
        if text.count(substr) >= 5:
            return True
    return False


# ---------------------------------------------------------------------------
# Main extraction logic
# ---------------------------------------------------------------------------
def collect_candidates(dataset) -> list[dict]:
    """Iterate over all problems and collect candidate solutions.

    For each problem, parse solutions, tokenize, and keep those in the
    200-500 token range. Solutions in 500-700 range are truncated.
    """
    candidates = []

    for idx in range(len(dataset)):
        row = dataset[idx]
        solutions = parse_solutions(row.get("solutions", ""))

        for sol_idx, solution in enumerate(solutions):
            solution = solution.strip()
            if not solution:
                continue

            tok_count = count_tokens(solution)

            # Accept solutions in range, or truncate if slightly over
            was_truncated = False
            if MIN_TOKENS <= tok_count <= MAX_TOKENS:
                final_text = solution
            elif MAX_TOKENS < tok_count <= MAX_TOKENS + 200:
                final_text = truncate_code_to_tokens(solution, TRUNCATION_TARGET)
                tok_count = count_tokens(final_text)
                was_truncated = True
            else:
                continue

            if is_degenerate(final_text):
                continue

            candidates.append({
                "code": final_text,
                "token_count": tok_count,
                "problem_id": row.get("problem_id", idx),
                "difficulty": row.get("difficulty", "unknown"),
                "solution_index": sol_idx,
                "dataset_index": idx,
                "was_truncated": was_truncated,
            })

    return candidates


def sample_solutions(candidates: list[dict], n: int, seed: int) -> list[dict]:
    """Sample n solutions, max 1 per problem for diversity."""
    rng = random.Random(seed)

    # Group by problem_id, pick one per problem
    by_problem: dict[int, list[dict]] = {}
    for c in candidates:
        pid = c["problem_id"]
        if pid not in by_problem:
            by_problem[pid] = []
        by_problem[pid].append(c)

    # Pick one random solution per problem
    unique_candidates = []
    for pid, sols in by_problem.items():
        unique_candidates.append(rng.choice(sols))

    if len(unique_candidates) < n:
        print(
            f"WARNING: Only {len(unique_candidates)} unique problems with "
            f"qualifying solutions (need {n}). Allowing multiple per problem."
        )
        unique_candidates = candidates

    rng.shuffle(unique_candidates)
    return unique_candidates[:n]


def build_output(samples: list[dict]) -> dict:
    """Build output JSON matching the generation output format."""
    generations = []
    for i, sample in enumerate(samples):
        generations.append({
            "id": i,
            "domain": "code_python",
            "model_type": "human",
            "model_id": DATASET_ID,
            "raw_text": sample["code"],
            "processed_text": sample["code"],
            "is_degenerate": False,
            "finish_reason": "natural",
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": sample["token_count"],
            },
            "prefix_used": None,
            "instruction_used": None,
            "source_meta": {
                "dataset_id": DATASET_ID,
                "problem_id": sample["problem_id"],
                "dataset_index": sample["dataset_index"],
                "difficulty": sample["difficulty"],
                "solution_index": sample["solution_index"],
                "was_truncated": sample["was_truncated"],
            },
        })

    return {
        "domain": "code_python",
        "model_type": "human",
        "model_id": DATASET_ID,
        "generation_params": None,
        "num_generations": len(generations),
        "num_degenerate": 0,
        "generations": generations,
    }


# ---------------------------------------------------------------------------
# C4 news extraction
# ---------------------------------------------------------------------------
C4_MIN_TOKENS = 300
C4_MAX_TOKENS = 600
C4_TARGET_TOKENS = 400


def collect_c4_candidates(dataset_iter, max_candidates: int = 200) -> list[dict]:
    """Stream through C4 realnewslike and collect candidate documents.

    Accepts documents with 300-600 tokens.  Documents in the 400-800 range
    are truncated at the last sentence boundary to ~400 tokens.
    """
    candidates = []
    seen = 0

    for doc in dataset_iter:
        text = (doc.get("text") or "").strip()
        if not text:
            continue

        seen += 1
        tok_count = count_tokens(text)

        was_truncated = False
        if C4_MIN_TOKENS <= tok_count <= C4_TARGET_TOKENS:
            final_text = text
        elif C4_TARGET_TOKENS < tok_count <= C4_MAX_TOKENS:
            final_text = truncate_prose_at_sentence(text, C4_TARGET_TOKENS)
            tok_count = count_tokens(final_text)
            was_truncated = True
        else:
            continue

        if is_degenerate(final_text):
            continue

        candidates.append({
            "text": final_text,
            "token_count": tok_count,
            "url": doc.get("url", ""),
            "timestamp": doc.get("timestamp", ""),
            "was_truncated": was_truncated,
        })

        if len(candidates) >= max_candidates:
            break

    print(f"  Scanned {seen} documents, found {len(candidates)} candidates")
    return candidates


def build_prose_output(
    samples: list[dict],
    domain: str,
    dataset_id: str,
    source_meta_fn,
) -> dict:
    """Build output JSON for prose human baselines (C4, peS2o)."""
    generations = []
    for i, sample in enumerate(samples):
        generations.append({
            "id": i,
            "domain": domain,
            "model_type": "human",
            "model_id": dataset_id,
            "raw_text": sample["text"],
            "processed_text": sample["text"],
            "is_degenerate": False,
            "finish_reason": "natural",
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": sample["token_count"],
            },
            "prefix_used": None,
            "instruction_used": None,
            "source_meta": source_meta_fn(sample),
        })

    return {
        "domain": domain,
        "model_type": "human",
        "model_id": dataset_id,
        "generation_params": None,
        "num_generations": len(generations),
        "num_degenerate": 0,
        "generations": generations,
    }


def prepare_c4_news():
    """Extract 30 news-like human-written passages from C4 (realnewslike)."""
    print("\n" + "=" * 60)
    print("Extracting Human Baseline: News from C4 (realnewslike)")
    print("=" * 60)

    print("\nLoading allenai/c4 (realnewslike, streaming)...")
    dataset = load_dataset(
        "allenai/c4", "realnewslike", split="train", streaming=True
    )
    shuffled = dataset.shuffle(seed=SEED, buffer_size=10_000)

    print(f"Filtering documents ({C4_MIN_TOKENS}-{C4_MAX_TOKENS} tokens)...")
    candidates = collect_c4_candidates(shuffled, max_candidates=200)

    if len(candidates) < NUM_SAMPLES:
        print(f"WARNING: Only found {len(candidates)} candidates (need {NUM_SAMPLES})")

    # Sample
    rng = random.Random(SEED)
    rng.shuffle(candidates)
    selected = candidates[:NUM_SAMPLES]

    # Build output
    output = build_prose_output(
        selected,
        domain="news_articles",
        dataset_id="allenai/c4",
        source_meta_fn=lambda s: {
            "dataset_id": "allenai/c4",
            "config": "realnewslike",
            "url": s["url"],
            "timestamp": s["timestamp"],
            "was_truncated": s["was_truncated"],
        },
    )

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "news_articles.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(selected)} samples to {output_path}")
    _print_token_stats(selected)


# ---------------------------------------------------------------------------
# peS2o science extraction
# ---------------------------------------------------------------------------
PES2O_TARGET_TOKENS = 400


def collect_pes2o_candidates(dataset_iter, max_candidates: int = 200) -> list[dict]:
    """Stream through peS2o and collect candidate documents.

    Since peS2o papers have ≥500 words (~350+ tokens), most are long enough.
    We extract the first ~400 tokens at a sentence boundary.
    """
    candidates = []
    seen = 0

    for doc in dataset_iter:
        text = (doc.get("text") or "").strip()
        if not text:
            continue

        seen += 1
        tok_count = count_tokens(text)

        # Skip very short documents (shouldn't happen with peS2o's ≥500-word filter)
        if tok_count < 200:
            continue

        # Extract first ~400 tokens at sentence boundary
        if tok_count > PES2O_TARGET_TOKENS:
            final_text = truncate_prose_at_sentence(text, PES2O_TARGET_TOKENS)
            tok_count = count_tokens(final_text)
            was_truncated = True
        else:
            final_text = text
            was_truncated = False

        if is_degenerate(final_text):
            continue

        candidates.append({
            "text": final_text,
            "token_count": tok_count,
            "doc_id": doc.get("id", ""),
            "source": doc.get("source", ""),
            "created": doc.get("created", ""),
            "was_truncated": was_truncated,
        })

        if len(candidates) >= max_candidates:
            break

    print(f"  Scanned {seen} documents, found {len(candidates)} candidates")
    return candidates


def prepare_pes2o_science():
    """Extract 30 scientific paper passages from peS2o (v2)."""
    print("\n" + "=" * 60)
    print("Extracting Human Baseline: Science from peS2o (v2)")
    print("=" * 60)

    print("\nLoading allenai/peS2o (v2, train split, streaming)...")
    dataset = load_dataset(
        "allenai/peS2o", "v2", split="train", streaming=True,
        trust_remote_code=True,
    )
    shuffled = dataset.shuffle(seed=SEED, buffer_size=10_000)

    print(f"Extracting first ~{PES2O_TARGET_TOKENS} tokens per document...")
    candidates = collect_pes2o_candidates(shuffled, max_candidates=200)

    if len(candidates) < NUM_SAMPLES:
        print(f"WARNING: Only found {len(candidates)} candidates (need {NUM_SAMPLES})")

    # Sample
    rng = random.Random(SEED)
    rng.shuffle(candidates)
    selected = candidates[:NUM_SAMPLES]

    # Build output
    output = build_prose_output(
        selected,
        domain="scientific_abstracts",
        dataset_id="allenai/peS2o",
        source_meta_fn=lambda s: {
            "dataset_id": "allenai/peS2o",
            "config": "v2",
            "doc_id": s["doc_id"],
            "source": s["source"],
            "created": s["created"],
            "was_truncated": s["was_truncated"],
        },
    )

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "scientific_abstracts.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(selected)} samples to {output_path}")
    _print_token_stats(selected)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _print_token_stats(selected: list[dict]):
    """Print token count summary for selected samples."""
    token_counts = [s["token_count"] for s in selected]
    print(f"\nToken count statistics:")
    print(f"  Min:  {min(token_counts)}")
    print(f"  Max:  {max(token_counts)}")
    print(f"  Mean: {sum(token_counts) / len(token_counts):.0f}")
    truncated = sum(1 for s in selected if s["was_truncated"])
    print(f"  Truncated: {truncated}/{len(selected)}")


def prepare_apps_code():
    """Extract 30 human-written Python code solutions from APPS."""
    print("\n" + "=" * 60)
    print("Extracting Human Baseline: Python Code from APPS")
    print("=" * 60)

    print(f"\nLoading {DATASET_ID} (train split, via Parquet)...")
    parquet_url = (
        "hf://datasets/codeparrot/apps@refs%2Fconvert%2Fparquet/all/train/*.parquet"
    )
    dataset = load_dataset("parquet", data_files={"train": parquet_url}, split="train")
    print(f"Loaded {len(dataset)} problems")

    print(f"\nFiltering solutions ({MIN_TOKENS}-{MAX_TOKENS} tokens)...")
    candidates = collect_candidates(dataset)
    print(f"Found {len(candidates)} qualifying solutions")

    unique_problems = len(set(c["problem_id"] for c in candidates))
    print(f"From {unique_problems} unique problems")

    print(f"\nSampling {NUM_SAMPLES} solutions (seed={SEED})...")
    selected = sample_solutions(candidates, NUM_SAMPLES, SEED)

    output = build_output(selected)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "code_python.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(selected)} samples to {output_path}")
    _print_token_stats(selected)


DOMAIN_EXTRACTORS = {
    "code_python": prepare_apps_code,
    "news_articles": prepare_c4_news,
    "scientific_abstracts": prepare_pes2o_science,
}

ALL_DOMAINS = list(DOMAIN_EXTRACTORS.keys())


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract human-written text baselines for AI detection experiments"
    )
    parser.add_argument(
        "--domain",
        choices=ALL_DOMAINS + ["all"],
        default="all",
        help="Which domain to extract (default: all)",
    )
    args = parser.parse_args()

    domains = ALL_DOMAINS if args.domain == "all" else [args.domain]

    print("=" * 60)
    print("Extracting Human Baselines for AI Detection Experiment")
    print(f"Domains: {', '.join(domains)}")
    print("=" * 60)

    for domain in domains:
        DOMAIN_EXTRACTORS[domain]()

    print("\n" + "=" * 60)
    print("Done! Run detectors with:")
    for domain in domains:
        print(f"  uv run python scripts/evaluate_sapling.py --model human --domain {domain}")
    print("=" * 60)


if __name__ == "__main__":
    main()
