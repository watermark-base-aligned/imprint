"""
Export all 30 samples from each domain into a single concatenated text file.

This script creates one .txt file per domain per model, containing all 30 samples
concatenated together (processed_text only, no metadata).

Usage:
    uv run python scripts/export_concatenated.py
    uv run python scripts/export_concatenated.py --model base
    uv run python scripts/export_concatenated.py --domain news_articles
"""

import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
GENERATIONS_DIR = PROJECT_ROOT / "data" / "generations"
OUTPUT_DIR = PROJECT_ROOT / "data" / "concatenated_texts"

DOMAINS = [
    "college_essays",
    "news_articles",
    "scientific_abstracts",
    "creative_fiction",
    "code_python",
]

MODEL_DIRS = {
    "base": "llama3.1-70b-base",
    "instruct": "llama3.1-70b-instruct",
    "human": "human",
}


# ---------------------------------------------------------------------------
# Export function
# ---------------------------------------------------------------------------
def export_concatenated(model_type: str, domain: str) -> dict:
    """
    Export all samples for a domain as one concatenated text file.

    Returns:
        dict with statistics (total_samples, included_samples, skipped)
    """
    model_dir = MODEL_DIRS[model_type]
    input_path = GENERATIONS_DIR / model_dir / f"{domain}.json"

    if not input_path.exists():
        raise FileNotFoundError(f"Generations not found: {input_path}")

    # Load generations
    with open(input_path) as f:
        data = json.load(f)

    generations = data["generations"]

    # Create output directory
    output_subdir = OUTPUT_DIR / model_dir
    output_subdir.mkdir(parents=True, exist_ok=True)
    output_path = output_subdir / f"{domain}.txt"

    # Concatenate all processed texts
    concatenated_texts = []
    num_skipped = 0

    for gen in generations:
        text = gen["processed_text"]
        is_degenerate = gen.get("is_degenerate", False)

        # Skip degenerate samples
        if is_degenerate:
            num_skipped += 1
            continue

        concatenated_texts.append(text)

    # Write to file
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(concatenated_texts))

    stats = {
        "total_samples": len(generations),
        "included_samples": len(concatenated_texts),
        "skipped": num_skipped,
        "output_path": output_path,
    }

    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Export all samples per domain as concatenated text files"
    )
    parser.add_argument(
        "--model",
        choices=["base", "instruct", "human", "both", "all"],
        default="both",
        help="Which model to export: both=base+instruct, all=base+instruct+human (default: both)",
    )
    parser.add_argument(
        "--domain",
        choices=DOMAINS + ["all"],
        default="all",
        help="Which domain to export (default: all)",
    )

    args = parser.parse_args()

    # Determine which models and domains to export
    if args.model == "both":
        models = ["base", "instruct"]
    elif args.model == "all":
        models = ["base", "instruct", "human"]
    else:
        models = [args.model]
    domains = DOMAINS if args.domain == "all" else [args.domain]

    print("=" * 60)
    print("Export Concatenated Texts")
    print("=" * 60)
    print(f"Models:  {', '.join(models)}")
    print(f"Domains: {', '.join(domains)}")
    print("=" * 60)

    all_stats = []

    for model_type in models:
        for domain in domains:
            try:
                stats = export_concatenated(model_type, domain)
                all_stats.append({
                    "model": model_type,
                    "domain": domain,
                    **stats
                })

                print(f"\n{model_type:10} | {domain:25} | {stats['included_samples']:2}/{stats['total_samples']:2} samples")
                print(f"  → {stats['output_path']}")

            except FileNotFoundError as e:
                print(f"\nERROR: {e}")
                continue

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    total_included = sum(s['included_samples'] for s in all_stats)
    total_skipped = sum(s['skipped'] for s in all_stats)

    print(f"Total samples included: {total_included}")
    print(f"Total samples skipped:  {total_skipped}")
    print(f"\nOutput directory: {OUTPUT_DIR}/")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    exit(main())
