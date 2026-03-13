"""
Analyze AI detection results from saved JSON files (no API calls).

This script reads previously saved detection results and computes statistics:
- Average AI score per domain
- Average AI score per model type (base vs instruct)
- Overall statistics and comparisons

Usage:
    uv run python scripts/analyze_results.py
    uv run python scripts/analyze_results.py --detector sapling
    uv run python scripts/analyze_results.py --detector gptzero
    uv run python scripts/analyze_results.py --export-csv results.csv
"""

import argparse
import json
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "data" / "detection_results"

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
# Analysis functions
# ---------------------------------------------------------------------------
def load_detection_results(detector: str, model_type: str, domain: str) -> dict | None:
    """Load detection results from JSON file."""
    model_dir = MODEL_DIRS[model_type]
    path = RESULTS_DIR / detector / model_dir / f"{domain}.json"

    if not path.exists():
        return None

    with open(path) as f:
        return json.load(f)


def extract_scores(results: dict) -> list[float]:
    """Extract AI detection scores from results, skipping errors and degenerate samples."""
    scores = []
    for sample in results.get("results", []):
        # Skip if degenerate or skipped
        if sample.get("skipped") or sample.get("is_degenerate"):
            continue

        # Extract score based on detector format
        detection = sample.get("detection", {})
        if detection.get("success"):
            score = detection.get("score")
            if score is not None:
                scores.append(score)

    return scores


def compute_statistics(scores: list[float]) -> dict[str, Any]:
    """Compute statistics for a list of scores."""
    if not scores:
        return {
            "count": 0,
            "mean": None,
            "min": None,
            "max": None,
            "std": None,
        }

    mean = sum(scores) / len(scores)
    variance = sum((x - mean) ** 2 for x in scores) / len(scores)
    std = variance ** 0.5

    return {
        "count": len(scores),
        "mean": mean,
        "min": min(scores),
        "max": max(scores),
        "std": std,
    }


def analyze_detector(detector: str) -> dict[str, Any]:
    """Analyze all results for a given detector."""
    print(f"\n{'=' * 60}")
    print(f"Analyzing {detector.upper()} Results")
    print(f"{'=' * 60}\n")

    # Collect scores by domain and model type
    results_by_domain = {}
    results_by_model = {"base": [], "instruct": [], "human": []}
    all_scores = []

    for model_type in ["base", "instruct", "human"]:
        print(f"{model_type.upper()} MODEL:")
        print("-" * 40)

        for domain in DOMAINS:
            results = load_detection_results(detector, model_type, domain)

            if results is None:
                print(f"  {domain:25s} — No results found")
                continue

            scores = extract_scores(results)
            stats = compute_statistics(scores)

            # Store for aggregation
            if domain not in results_by_domain:
                results_by_domain[domain] = {"base": [], "instruct": [], "human": []}
            results_by_domain[domain][model_type] = scores
            results_by_model[model_type].extend(scores)
            all_scores.extend(scores)

            # Print per-domain stats
            if stats["count"] > 0:
                print(
                    f"  {domain:25s} — "
                    f"mean: {stats['mean']:.2%} | "
                    f"std: {stats['std']:.2%} | "
                    f"n={stats['count']}"
                )
            else:
                print(f"  {domain:25s} — No valid samples")

        print()

    # Print aggregate statistics
    print("=" * 60)
    print("AGGREGATE STATISTICS")
    print("=" * 60)

    for model_type in ["base", "instruct", "human"]:
        stats = compute_statistics(results_by_model[model_type])
        if stats["count"] > 0:
            print(
                f"{model_type.upper():8s} — "
                f"mean: {stats['mean']:.2%} | "
                f"std: {stats['std']:.2%} | "
                f"n={stats['count']}"
            )

    overall_stats = compute_statistics(all_scores)
    if overall_stats["count"] > 0:
        print(
            f"{'OVERALL':8s} — "
            f"mean: {overall_stats['mean']:.2%} | "
            f"std: {overall_stats['std']:.2%} | "
            f"n={overall_stats['count']}"
        )

    # Compute pairwise differences
    means = {}
    for model_type in ["base", "instruct", "human"]:
        m = compute_statistics(results_by_model[model_type])["mean"]
        if m is not None:
            means[model_type] = m

    if "instruct" in means and "base" in means:
        diff = means["instruct"] - means["base"]
        print(f"\nInstruct vs Base difference: {diff:+.2%}")
        if diff > 0:
            print(f"  → Instruct model is {diff:.2%} MORE detectable")
        else:
            print(f"  → Base model is {abs(diff):.2%} MORE detectable")

    if "human" in means:
        print(f"\nHuman baseline avg AI score: {means['human']:.2%}")
        if "base" in means:
            diff = means["base"] - means["human"]
            print(f"  Base vs Human difference: {diff:+.2%}")
        if "instruct" in means:
            diff = means["instruct"] - means["human"]
            print(f"  Instruct vs Human difference: {diff:+.2%}")

    print("=" * 60)

    return {
        "detector": detector,
        "by_domain": results_by_domain,
        "by_model": results_by_model,
        "overall": all_scores,
    }


def export_to_csv(analysis: dict, output_path: str):
    """Export results to CSV for further analysis."""
    import csv

    rows = []

    # Header
    rows.append([
        "detector",
        "model_type",
        "domain",
        "sample_id",
        "ai_score",
    ])

    # Data
    detector = analysis["detector"]
    for domain, domain_data in analysis["by_domain"].items():
        for model_type, scores in domain_data.items():
            for i, score in enumerate(scores):
                rows.append([
                    detector,
                    model_type,
                    domain,
                    i,
                    score,
                ])

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"\nExported to: {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Analyze AI detection results (no API calls)"
    )
    parser.add_argument(
        "--detector",
        choices=["sapling", "gptzero", "all"],
        default="all",
        help="Which detector results to analyze (default: all)",
    )
    parser.add_argument(
        "--export-csv",
        metavar="PATH",
        help="Export results to CSV file",
    )

    args = parser.parse_args()

    detectors = ["sapling", "gptzero"] if args.detector == "all" else [args.detector]

    for detector in detectors:
        detector_dir = RESULTS_DIR / detector
        if not detector_dir.exists():
            print(f"\nNo results found for {detector} (directory does not exist)")
            continue

        analysis = analyze_detector(detector)

        if args.export_csv:
            csv_path = args.export_csv
            if len(detectors) > 1:
                # Multiple detectors: add detector name to filename
                base, ext = csv_path.rsplit(".", 1) if "." in csv_path else (csv_path, "csv")
                csv_path = f"{base}_{detector}.{ext}"
            export_to_csv(analysis, csv_path)

    return 0


if __name__ == "__main__":
    exit(main())
