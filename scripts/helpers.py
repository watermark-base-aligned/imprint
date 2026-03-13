"""
Shared utilities for the alignment watermark experiment.

Constants and helper functions used across generation, evaluation, and
client/server scripts.
"""

import json
import re
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "generation_config.yaml"
PREFIXES_DIR = PROJECT_ROOT / "data" / "prefixes"
GENERATIONS_DIR = PROJECT_ROOT / "data" / "generations"
PLAYGROUND_DIR = PROJECT_ROOT / "data" / "playground"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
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
}

SYSTEM_PROMPTS = {
    "college_essays": (
        "You are a college student writing an essay. "
        "Write naturally and directly without any preamble or meta-commentary."
    ),
    "news_articles": (
        "You are a journalist writing a news article. "
        "Write the article directly without any preamble."
    ),
    "scientific_abstracts": (
        "You are a researcher writing a scientific abstract. "
        "Write the abstract directly without any preamble."
    ),
    "creative_fiction": (
        "You are a creative writer. "
        "Write the story directly without any preamble or meta-commentary."
    ),
    "code_python": (
        "You are a Python programmer. "
        "Write only the function implementation code, no explanations or markdown."
    ),
}

DEFAULT_PORTS = {
    "base": 8100,
    "instruct": 8101,
}


# ---------------------------------------------------------------------------
# Config / data loading
# ---------------------------------------------------------------------------
def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def load_prefixes(domain: str) -> dict:
    path = PREFIXES_DIR / f"{domain}.json"
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------
def truncate_to_complete_sentence(text: str) -> str:
    """Truncate text to the last complete sentence."""
    if text.strip().startswith("def ") or text.strip().startswith("class "):
        return text.rstrip()
    matches = list(re.finditer(r'[.!?]["\')\]]?\s', text))
    if matches:
        last_match = matches[-1]
        return text[: last_match.end()].strip()
    return text.strip()


def detect_degenerate(text: str) -> bool:
    """Check if text is degenerate (excessive repetition or empty)."""
    if len(text.strip()) < 20:
        return True
    for i in range(0, min(len(text) - 20, 200)):
        substring = text[i : i + 20]
        if text.count(substring) >= 5:
            return True
    return False
