"""
Evaluate generated text samples using GPTZero API to detect AI-generated content.

This script reads the generated text samples from both base and instruct models,
sends them to GPTZero's API for AI detection, and saves the results.

Prerequisites:
    pip install requests
    export GPTZERO_API_KEY="your_api_key_here"

Get your API key from: https://gptzero.me/api

Usage:
    uv run python scripts/evaluate_gptzero.py
    uv run python scripts/evaluate_gptzero.py --model base
    uv run python scripts/evaluate_gptzero.py --domain news_articles
    uv run python scripts/evaluate_gptzero.py --dry-run  # Preview without API calls
"""

import json
import os
import time
from pathlib import Path
from typing import Any

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
GENERATIONS_DIR = PROJECT_ROOT / "data" / "generations"
RESULTS_DIR = PROJECT_ROOT / "data" / "detection_results"

GPTZERO_API_URL = "https://api.gptzero.me/v2/predict/text"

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
# GPTZero API Client
# ---------------------------------------------------------------------------
class GPTZeroClient:
    """Client for GPTZero API."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.headers = {
            "X-Api-Key": api_key,
            "Content-Type": "application/json",
        }
        self.rate_limit_delay = 1.0  # seconds between requests

    def check_text(self, text: str) -> dict[str, Any]:
        """
        Send text to GPTZero API and return detection results.

        Returns:
            dict with keys:
                - completely_generated_prob: probability text is entirely AI-generated (0-1)
                - average_generated_prob: average probability across sentences
                - sentences: list of sentence-level predictions
                - error: error message if request failed
        """
        payload = {"document": text}

        try:
            response = requests.post(
                GPTZERO_API_URL,
                headers=self.headers,
                json=payload,
                timeout=30,
            )

            if response.status_code == 200:
                data = response.json()
                return {
                    "success": True,
                    "completely_generated_prob": data.get("documents", [{}])[0].get(
                        "completely_generated_prob", None
                    ),
                    "average_generated_prob": data.get("documents", [{}])[0].get(
                        "average_generated_prob", None
                    ),
                    "class_probabilities": data.get("documents", [{}])[0].get(
                        "class_probabilities", {}
                    ),
                    "sentences": data.get("documents", [{}])[0].get("sentences", []),
                    "raw_response": data,
                }
            elif response.status_code == 429:
                return {
                    "success": False,
                    "error": "Rate limit exceeded",
                    "retry_after": response.headers.get("Retry-After", 60),
                }
            else:
                return {
                    "success": False,
                    "error": f"API error {response.status_code}: {response.text}",
                }

        except requests.exceptions.RequestException as e:
            return {
                "success": False,
                "error": f"Request failed: {str(e)}",
            }


# ---------------------------------------------------------------------------
# Main evaluation logic
# ---------------------------------------------------------------------------
def load_generations(model_type: str, domain: str) -> dict:
    """Load generated text samples from JSON file."""
    model_dir = MODEL_DIRS[model_type]
    path = GENERATIONS_DIR / model_dir / f"{domain}.json"

    if not path.exists():
        raise FileNotFoundError(f"Generations not found: {path}")

    with open(path) as f:
        return json.load(f)


def evaluate_samples(
    client: GPTZeroClient,
    model_type: str,
    domain: str,
    dry_run: bool = False,
) -> dict:
    """
    Evaluate all samples for a given model and domain.

    Returns:
        dict containing evaluation results for all samples
    """
    print(f"\n{'[DRY RUN] ' if dry_run else ''}Evaluating {model_type} model - {domain}...")

    data = load_generations(model_type, domain)
    generations = data["generations"]

    results = []
    num_processed = 0
    num_errors = 0

    for i, gen in enumerate(generations, 1):
        sample_id = gen["id"]
        text = gen["processed_text"]
        is_degenerate = gen.get("is_degenerate", False)

        print(f"  [{i}/{len(generations)}] Checking sample {sample_id}...", end=" ")

        if is_degenerate:
            print("SKIPPED (degenerate)")
            result = {
                "id": sample_id,
                "skipped": True,
                "reason": "degenerate",
            }
        elif dry_run:
            print(f"OK ({len(text)} chars)")
            result = {
                "id": sample_id,
                "text_length": len(text),
                "dry_run": True,
            }
        else:
            # Make API call
            detection_result = client.check_text(text)
            time.sleep(client.rate_limit_delay)  # Rate limiting

            if detection_result["success"]:
                prob = detection_result["completely_generated_prob"]
                print(f"AI prob: {prob:.2%}")
                num_processed += 1
            else:
                print(f"ERROR: {detection_result['error']}")
                num_errors += 1

            result = {
                "id": sample_id,
                "text_length": len(text),
                "is_degenerate": is_degenerate,
                "detection": detection_result,
            }

        results.append(result)

    summary = {
        "model_type": model_type,
        "domain": domain,
        "total_samples": len(generations),
        "processed": num_processed if not dry_run else 0,
        "errors": num_errors,
        "skipped": sum(1 for r in results if r.get("skipped", False)),
        "dry_run": dry_run,
        "results": results,
    }

    return summary


def save_results(results: dict, model_type: str, domain: str):
    """Save evaluation results to JSON file."""
    output_dir = RESULTS_DIR / "gptzero" / MODEL_DIRS[model_type]
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{domain}.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"  Saved results to {output_path}")


def print_summary(all_results: list[dict]):
    """Print summary statistics across all evaluations."""
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    total_samples = sum(r["total_samples"] for r in all_results)
    total_processed = sum(r["processed"] for r in all_results)
    total_errors = sum(r["errors"] for r in all_results)
    total_skipped = sum(r["skipped"] for r in all_results)

    print(f"Total samples:     {total_samples}")
    print(f"Successfully processed: {total_processed}")
    print(f"Errors:           {total_errors}")
    print(f"Skipped (degenerate): {total_skipped}")

    if not all_results[0]["dry_run"]:
        # Calculate average detection probabilities by model type
        base_probs = []
        instruct_probs = []

        for result in all_results:
            model_type = result["model_type"]
            for sample in result["results"]:
                if (
                    sample.get("detection", {}).get("success")
                    and not sample.get("skipped")
                ):
                    prob = sample["detection"]["completely_generated_prob"]
                    if model_type == "base":
                        base_probs.append(prob)
                    else:
                        instruct_probs.append(prob)

        if base_probs:
            print(f"\nBase model avg AI probability:     {sum(base_probs)/len(base_probs):.2%}")
        if instruct_probs:
            print(f"Instruct model avg AI probability: {sum(instruct_probs)/len(instruct_probs):.2%}")

    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate generated texts using GPTZero API"
    )
    parser.add_argument(
        "--model",
        choices=["base", "instruct", "human", "both", "all"],
        default="both",
        help="Which model to evaluate (default: both)",
    )
    parser.add_argument(
        "--domain",
        choices=DOMAINS + ["all"],
        default="all",
        help="Which domain to evaluate (default: all)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview without making API calls",
    )

    args = parser.parse_args()

    # Get API key
    api_key = os.environ.get("GPTZERO_API_KEY")
    if not api_key and not args.dry_run:
        print("ERROR: GPTZERO_API_KEY environment variable not set")
        print("\nGet your API key from: https://gptzero.me/api")
        print("Then set it with: export GPTZERO_API_KEY='your_key_here'")
        return 1

    # Determine which models and domains to evaluate
    if args.model == "both":
        models = ["base", "instruct"]
    elif args.model == "all":
        models = ["base", "instruct", "human"]
    else:
        models = [args.model]
    domains = DOMAINS if args.domain == "all" else [args.domain]

    total_samples = len(models) * len(domains) * 30
    estimated_cost = total_samples * 0.01  # Rough estimate, adjust based on GPTZero pricing

    print("=" * 60)
    print("GPTZero AI Detection Evaluation")
    print("=" * 60)
    print(f"Models:  {', '.join(models)}")
    print(f"Domains: {', '.join(domains)}")
    print(f"Total samples: {total_samples}")
    if not args.dry_run:
        print(f"Estimated cost: ~${estimated_cost:.2f} (check current GPTZero pricing)")
    print("=" * 60)

    if not args.dry_run:
        confirm = input("\nProceed with API calls? [y/N]: ")
        if confirm.lower() != "y":
            print("Aborted.")
            return 0

    # Initialize client
    client = GPTZeroClient(api_key) if not args.dry_run else None

    # Run evaluations
    all_results = []
    for model_type in models:
        for domain in domains:
            try:
                results = evaluate_samples(
                    client,
                    model_type,
                    domain,
                    dry_run=args.dry_run,
                )
                all_results.append(results)

                if not args.dry_run:
                    save_results(results, model_type, domain)

            except FileNotFoundError as e:
                print(f"  ERROR: {e}")
                continue
            except KeyboardInterrupt:
                print("\n\nInterrupted by user. Saving partial results...")
                if not args.dry_run and all_results:
                    save_results(results, model_type, domain)
                return 1

    # Print summary
    if all_results:
        print_summary(all_results)

    if args.dry_run:
        print("\nDry run complete. Run without --dry-run to perform actual API calls.")
    else:
        print(f"\nResults saved to: {RESULTS_DIR}/gptzero/")

    return 0


if __name__ == "__main__":
    exit(main())
