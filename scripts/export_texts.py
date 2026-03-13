"""
Export generated text samples to individual .txt files for easy review or manual submission.

This script reads the generated text samples from JSON files and exports them as
plain text files, organized by model and domain.

Usage:
    uv run python scripts/export_texts.py
    uv run python scripts/export_texts.py --model base
    uv run python scripts/export_texts.py --domain news_articles
    uv run python scripts/export_texts.py --raw  # Export raw_text instead of processed_text
    uv run python scripts/export_texts.py --combined  # One file per domain with all samples
"""

import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
GENERATIONS_DIR = PROJECT_ROOT / "data" / "generations"
TEXTS_DIR = PROJECT_ROOT / "data" / "texts"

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
# Export functions
# ---------------------------------------------------------------------------
def load_generations(model_type: str, domain: str) -> dict:
    """Load generated text samples from JSON file."""
    model_dir = MODEL_DIRS[model_type]
    path = GENERATIONS_DIR / model_dir / f"{domain}.json"

    if not path.exists():
        raise FileNotFoundError(f"Generations not found: {path}")

    with open(path) as f:
        return json.load(f)


def export_individual_files(
    model_type: str,
    domain: str,
    use_raw: bool = False,
) -> int:
    """
    Export each sample as a separate .txt file.

    Returns:
        Number of files exported
    """
    data = load_generations(model_type, domain)
    generations = data["generations"]

    model_dir = MODEL_DIRS[model_type]
    output_dir = TEXTS_DIR / "individual" / model_dir / domain
    output_dir.mkdir(parents=True, exist_ok=True)

    text_field = "raw_text" if use_raw else "processed_text"
    num_exported = 0

    for gen in generations:
        sample_id = gen["id"]
        text = gen[text_field]
        is_degenerate = gen.get("is_degenerate", False)

        # Skip degenerate samples
        if is_degenerate:
            continue

        # Save to file
        output_path = output_dir / f"{sample_id}.txt"
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)

        num_exported += 1

    return num_exported


def export_combined_file(
    model_type: str,
    domain: str,
    use_raw: bool = False,
) -> int:
    """
    Export all samples for a domain into a single .txt file with separators.

    Returns:
        Number of samples included
    """
    data = load_generations(model_type, domain)
    generations = data["generations"]

    model_dir = MODEL_DIRS[model_type]
    output_dir = TEXTS_DIR / "combined" / model_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    text_field = "raw_text" if use_raw else "processed_text"
    output_path = output_dir / f"{domain}.txt"

    num_included = 0

    with open(output_path, "w", encoding="utf-8") as f:
        # Write header
        f.write("=" * 80 + "\n")
        f.write(f"Generated Texts: {model_type.upper()} Model - {domain}\n")
        f.write(f"Text field: {text_field}\n")
        f.write(f"Total samples: {len(generations)}\n")
        f.write("=" * 80 + "\n\n")

        # Write each sample
        for i, gen in enumerate(generations, 1):
            sample_id = gen["id"]
            text = gen[text_field]
            is_degenerate = gen.get("is_degenerate", False)

            # Write separator and metadata
            f.write("-" * 80 + "\n")
            f.write(f"Sample {i}/{len(generations)} - ID: {sample_id}\n")
            if is_degenerate:
                f.write("WARNING: Flagged as degenerate (repetitive/empty)\n")
            f.write("-" * 80 + "\n\n")

            # Write text
            f.write(text)
            f.write("\n\n")

            if not is_degenerate:
                num_included += 1

    return num_included


def export_statistics_file(
    model_type: str,
    domain: str,
) -> None:
    """Export a statistics summary file for a domain."""
    data = load_generations(model_type, domain)
    generations = data["generations"]

    model_dir = MODEL_DIRS[model_type]
    output_dir = TEXTS_DIR / "stats" / model_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{domain}_stats.txt"

    with open(output_path, "w", encoding="utf-8") as f:
        # Header
        f.write("=" * 80 + "\n")
        f.write(f"Generation Statistics: {model_type.upper()} Model - {domain}\n")
        f.write("=" * 80 + "\n\n")

        # Metadata
        f.write(f"Model ID: {data['model_id']}\n")
        f.write(f"Domain: {data['domain']}\n")
        f.write(f"Total samples: {data['num_generations']}\n")
        f.write(f"Degenerate samples: {data['num_degenerate']}\n")
        f.write(f"Valid samples: {data['num_generations'] - data['num_degenerate']}\n\n")

        # Generation parameters
        f.write("Generation Parameters:\n")
        for key, value in data['generation_params'].items():
            f.write(f"  {key}: {value}\n")
        f.write("\n")

        # Per-sample statistics
        f.write("Per-Sample Statistics:\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'ID':<15} {'Length':<10} {'Tokens':<10} {'Degenerate':<12} {'Finish Reason':<15}\n")
        f.write("-" * 80 + "\n")

        for gen in generations:
            sample_id = gen['id']
            text_length = len(gen['processed_text'])
            tokens = gen['usage']['completion_tokens']
            is_degen = "Yes" if gen.get('is_degenerate', False) else "No"
            finish = gen['finish_reason']

            f.write(f"{sample_id:<15} {text_length:<10} {tokens:<10} {is_degen:<12} {finish:<15}\n")

        f.write("-" * 80 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Export generated texts to .txt files"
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
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Export raw_text instead of processed_text",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Export as combined files (one per domain) instead of individual files",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Also export statistics files",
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

    text_type = "raw_text" if args.raw else "processed_text"
    export_mode = "combined" if args.combined else "individual"

    print("=" * 60)
    print("Export Generated Texts")
    print("=" * 60)
    print(f"Models:  {', '.join(models)}")
    print(f"Domains: {', '.join(domains)}")
    print(f"Text field: {text_type}")
    print(f"Export mode: {export_mode}")
    print("=" * 60)

    total_exported = 0

    for model_type in models:
        for domain in domains:
            try:
                print(f"\nExporting {model_type} model - {domain}...", end=" ")

                if args.combined:
                    count = export_combined_file(model_type, domain, args.raw)
                    print(f"{count} samples exported")
                else:
                    count = export_individual_files(model_type, domain, args.raw)
                    print(f"{count} files exported")

                total_exported += count

                # Export stats if requested
                if args.stats:
                    export_statistics_file(model_type, domain)
                    print(f"  Statistics exported")

            except FileNotFoundError as e:
                print(f"ERROR: {e}")
                continue

    print("\n" + "=" * 60)
    print(f"Total exported: {total_exported} {'samples' if args.combined else 'files'}")
    print(f"Output directory: {TEXTS_DIR}/")
    print("=" * 60)

    # Show directory structure
    print("\nDirectory structure:")
    if args.combined:
        print(f"  {TEXTS_DIR}/combined/")
        for model in models:
            print(f"    {MODEL_DIRS[model]}/")
            for domain in domains:
                print(f"      {domain}.txt")
    else:
        print(f"  {TEXTS_DIR}/individual/")
        for model in models:
            print(f"    {MODEL_DIRS[model]}/")
            for domain in domains:
                print(f"      {domain}/")
                print(f"        sample_000.txt, sample_001.txt, ...")

    if args.stats:
        print(f"\n  {TEXTS_DIR}/stats/")
        for model in models:
            print(f"    {MODEL_DIRS[model]}/")
            for domain in domains:
                print(f"      {domain}_stats.txt")

    return 0


if __name__ == "__main__":
    exit(main())
