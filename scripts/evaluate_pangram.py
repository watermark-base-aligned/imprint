"""
Evaluate text samples using Pangram AI Detector API (v3).

This script reads a text file containing multiple generations separated by
"\\n\\n==========\\n\\n", sends each sample to Pangram's v3 API for AI detection,
and saves the results.

Prerequisites:
    pip install requests python-dotenv
    export PANGRAM_API_KEY="your_api_key_here"

Usage:
    uv run python scripts/evaluate_pangram.py --file path/to/generations.txt
    uv run python scripts/evaluate_pangram.py --file path/to/generations.txt --output results.json
    uv run python scripts/evaluate_pangram.py --file path/to/generations.txt --dry-run
"""

import json
import os
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "data" / "detection_results"

PANGRAM_API_URL = "https://text.api.pangram.com/v3"
SAMPLE_SEPARATOR = "\n\n==========\n\n"


# ---------------------------------------------------------------------------
# Pangram API Client
# ---------------------------------------------------------------------------
class PangramClient:
    """Client for Pangram AI Detection API (v3)."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.rate_limit_delay = 1.0  # seconds between requests

    def check_text(self, text: str) -> dict[str, Any]:
        """
        Send text to Pangram v3 API and return detection results.

        Returns:
            dict with keys:
                - success: whether the request succeeded
                - fraction_ai: AI-generated proportion (0-1)
                - fraction_ai_assisted: AI-assisted proportion (0-1)
                - fraction_human: human-written proportion (0-1)
                - prediction_short: brief classification string
                - headline: classification headline
                - raw_response: full API response
                - error: error message if request failed
        """
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
        }
        payload = {"text": text}

        try:
            response = requests.post(
                PANGRAM_API_URL,
                headers=headers,
                json=payload,
                timeout=30,
            )

            if response.status_code == 200:
                data = response.json()
                return {
                    "success": True,
                    "fraction_ai": data.get("fraction_ai"),
                    "fraction_ai_assisted": data.get("fraction_ai_assisted"),
                    "fraction_human": data.get("fraction_human"),
                    "prediction_short": data.get("prediction_short"),
                    "headline": data.get("headline"),
                    "raw_response": data,
                }
            elif response.status_code == 429:
                return {
                    "success": False,
                    "error": "Rate limit exceeded",
                    "retry_after": response.headers.get("Retry-After", 60),
                }
            elif response.status_code == 401:
                return {
                    "success": False,
                    "error": "Invalid API key",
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
def load_samples(file_path: str) -> list[str]:
    """Load text samples from a file, split by separator."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    content = path.read_text(encoding="utf-8")
    samples = content.split(SAMPLE_SEPARATOR)
    # Strip whitespace and filter empty samples
    samples = [s.strip() for s in samples if s.strip()]
    return samples


def evaluate_samples(
    client: PangramClient | None,
    samples: list[str],
    output_path: Path | None = None,
    source_file: str = "",
    dry_run: bool = False,
) -> dict:
    """
    Evaluate all samples using Pangram API.
    Results are written to disk incrementally after each API response.

    Returns:
        dict containing evaluation results for all samples
    """
    results = []
    num_processed = 0
    num_errors = 0

    def _build_summary():
        return {
            "model_type": "baco",
            "source_file": source_file,
            "total_samples": len(samples),
            "processed": num_processed if not dry_run else 0,
            "errors": num_errors,
            "dry_run": dry_run,
            "results": results,
        }

    def _save_incremental():
        if output_path and not dry_run:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(_build_summary(), f, indent=2, ensure_ascii=False)

    for i, text in enumerate(samples):
        print(f"  [{i + 1}/{len(samples)}] Checking sample {i}...", end=" ")

        if dry_run:
            print(f"OK ({len(text)} chars)")
            result = {
                "id": i,
                "text_length": len(text),
                "dry_run": True,
            }
        else:
            detection_result = client.check_text(text)
            time.sleep(client.rate_limit_delay)

            if detection_result["success"]:
                frac_ai = detection_result["fraction_ai"]
                pred = detection_result["prediction_short"]
                print(f"AI: {frac_ai:.2%} ({pred})")
                num_processed += 1
            else:
                print(f"ERROR: {detection_result['error']}")
                num_errors += 1

            result = {
                "id": i,
                "text_length": len(text),
                "detection": detection_result,
            }

        results.append(result)
        _save_incremental()

    return _build_summary()


def save_results(results: dict, output_path: Path):
    """Save evaluation results to JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  Saved results to {output_path}")


def print_summary(results: dict):
    """Print summary statistics."""
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    print(f"Total samples:          {results['total_samples']}")
    print(f"Successfully processed: {results['processed']}")
    print(f"Errors:                 {results['errors']}")

    if not results["dry_run"]:
        scores = [
            r["detection"]["fraction_ai"]
            for r in results["results"]
            if r.get("detection", {}).get("success")
        ]
        if scores:
            avg = sum(scores) / len(scores)
            print(f"\nAvg fraction_ai:        {avg:.2%}")

            ai_assisted = [
                r["detection"]["fraction_ai_assisted"]
                for r in results["results"]
                if r.get("detection", {}).get("success")
            ]
            if ai_assisted:
                avg_assisted = sum(ai_assisted) / len(ai_assisted)
                print(f"Avg fraction_ai_assisted: {avg_assisted:.2%}")

            human = [
                r["detection"]["fraction_human"]
                for r in results["results"]
                if r.get("detection", {}).get("success")
            ]
            if human:
                avg_human = sum(human) / len(human)
                print(f"Avg fraction_human:     {avg_human:.2%}")

    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    import argparse

    load_dotenv(PROJECT_ROOT / ".env")

    parser = argparse.ArgumentParser(
        description="Evaluate text samples using Pangram AI Detector API (v3)"
    )
    parser.add_argument(
        "--file",
        required=True,
        help="Path to text file with samples separated by '\\n\\n==========\\n\\n'",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON file path (default: data/detection_results/pangram/baco/<input_stem>.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview without making API calls",
    )

    args = parser.parse_args()

    # Get API key
    api_key = os.environ.get("PANGRAM_API_KEY")
    if not api_key and not args.dry_run:
        print("ERROR: PANGRAM_API_KEY environment variable not set")
        print("\nSet it with: export PANGRAM_API_KEY='your_key_here'")
        print("Or add it to your .env file.")
        return 1

    # Load samples
    samples = load_samples(args.file)
    input_stem = Path(args.file).stem

    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = RESULTS_DIR / "pangram" / "baco" / f"{input_stem}.json"

    print("=" * 60)
    print("Pangram AI Detection Evaluation (v3)")
    print("=" * 60)
    print(f"Input file:    {args.file}")
    print(f"Total samples: {len(samples)}")
    print(f"Output:        {output_path}")
    print("=" * 60)

    if not args.dry_run:
        confirm = input("\nProceed with API calls? [y/N]: ")
        if confirm.lower() != "y":
            print("Aborted.")
            return 0

    # Initialize client
    client = PangramClient(api_key) if not args.dry_run else None

    # Run evaluation (results are saved incrementally after each API response)
    try:
        results = evaluate_samples(
            client,
            samples,
            output_path=output_path,
            source_file=str(args.file),
            dry_run=args.dry_run,
        )

    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Partial results already saved.")
        return 1

    # Print summary
    print_summary(results)

    if args.dry_run:
        print("\nDry run complete. Run without --dry-run to perform actual API calls.")
    else:
        print(f"\nResults saved to: {output_path}")

    return 0


if __name__ == "__main__":
    exit(main())
