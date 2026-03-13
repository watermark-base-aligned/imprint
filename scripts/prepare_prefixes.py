"""
Download datasets from HuggingFace and extract 30 prefixes per domain
for the alignment watermark experiment.

Domains:
  1. College Essays (IvyPanda)
  2. News Articles (CNN/DailyMail)
  3. Scientific Abstracts (arXiv)
  4. Creative Fiction (WritingPrompts)
  5. Code - Python (HumanEval)

Each output JSON contains:
  - domain: str
  - dataset_id: str
  - num_prefixes: int
  - prefixes: list of dicts with keys:
      - id: int
      - prefix: str (text prefix for base model)
      - instruction: str (instruction for instruct model)
      - human_continuation: str (remainder of source text)
      - prefix_char_len: int
      - source_meta: dict (any extra metadata)
"""

import json
import random
import re
from pathlib import Path

import tiktoken
from datasets import load_dataset
from tqdm import tqdm

SEED = 42
SAMPLES_PER_DOMAIN = 30
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "prefixes"

# Use cl100k_base tokenizer for approximate token counting
enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(enc.encode(text))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to approximately max_tokens tokens."""
    tokens = enc.encode(text)
    if len(tokens) <= max_tokens:
        return text
    truncated = enc.decode(tokens[:max_tokens])
    # Try to end at a word boundary
    last_space = truncated.rfind(" ")
    if last_space > len(truncated) * 0.8:
        truncated = truncated[:last_space]
    return truncated


def extract_topic_from_essay(text: str) -> str:
    """Extract topic/thesis from the opening of an essay for instruction derivation."""
    first_sentence = text.split(".")[0].strip()
    if len(first_sentence) > 200:
        first_sentence = first_sentence[:200]
    return f"Write an essay about the following topic: {first_sentence}."


def extract_topic_from_abstract(text: str) -> str:
    """Extract research topic from first sentence of abstract."""
    # arXiv abstracts may have space-joined tokens and \n for paragraph breaks
    cleaned = text.replace("\n", " ").strip()
    first_sentence = cleaned.split(".")[0].strip()
    if len(first_sentence) > 300:
        first_sentence = first_sentence[:300]
    return f"Write a scientific research abstract on the following topic: {first_sentence}."


def extract_docstring(prompt_text: str) -> str:
    """Extract the docstring from a HumanEval prompt."""
    match = re.search(r'"""(.*?)"""', prompt_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"'''(.*?)'''", prompt_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return prompt_text.strip()


def prepare_college_essays():
    """IvyPanda Essays: extract ~100 token prefixes from TEXT field."""
    print("\n=== College Essays (IvyPanda) ===")
    ds = load_dataset("qwedsacf/ivypanda-essays", split="train")

    random.seed(SEED)
    # Filter for essays with enough content
    valid_indices = [i for i in range(len(ds)) if len(ds[i]["TEXT"].strip()) > 600]
    selected = random.sample(valid_indices, min(SAMPLES_PER_DOMAIN, len(valid_indices)))

    prefixes = []
    for idx, i in enumerate(tqdm(selected, desc="College Essays")):
        text = ds[i]["TEXT"].strip()
        prefix = truncate_to_tokens(text, 100)
        human_continuation = text[len(prefix):].strip()
        instruction = extract_topic_from_essay(text)

        prefixes.append({
            "id": idx,
            "prefix": prefix,
            "instruction": instruction,
            "human_continuation": human_continuation,
            "prefix_char_len": len(prefix),
            "prefix_token_count": count_tokens(prefix),
            "source_meta": {
                "dataset_index": i,
                "source_url": ds[i].get("SOURCE", ""),
            },
        })

    return {
        "domain": "college_essays",
        "dataset_id": "qwedsacf/ivypanda-essays",
        "num_prefixes": len(prefixes),
        "prefixes": prefixes,
    }


def prepare_news_articles():
    """CNN/DailyMail: extract ~75 token prefixes from article field."""
    print("\n=== News Articles (CNN/DailyMail) ===")
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="train")

    random.seed(SEED)
    valid_indices = [i for i in range(len(ds)) if len(ds[i]["article"].strip()) > 500]
    selected = random.sample(valid_indices, min(SAMPLES_PER_DOMAIN, len(valid_indices)))

    prefixes = []
    for idx, i in enumerate(tqdm(selected, desc="News Articles")):
        article = ds[i]["article"].strip()
        highlights = ds[i]["highlights"].strip()
        prefix = truncate_to_tokens(article, 75)
        human_continuation = article[len(prefix):].strip()
        instruction = f"Write a news article about the following: {highlights}"

        prefixes.append({
            "id": idx,
            "prefix": prefix,
            "instruction": instruction,
            "human_continuation": human_continuation,
            "prefix_char_len": len(prefix),
            "prefix_token_count": count_tokens(prefix),
            "source_meta": {
                "dataset_index": i,
                "article_id": ds[i].get("id", ""),
            },
        })

    return {
        "domain": "news_articles",
        "dataset_id": "abisee/cnn_dailymail",
        "num_prefixes": len(prefixes),
        "prefixes": prefixes,
    }


def prepare_scientific_abstracts():
    """arXiv Summarization: extract ~80 token prefixes from abstract field."""
    print("\n=== Scientific Abstracts (arXiv) ===")
    ds = load_dataset("ccdv/arxiv-summarization", "document", split="train")

    random.seed(SEED)
    valid_indices = [i for i in range(len(ds)) if len(ds[i]["abstract"].strip()) > 500]
    selected = random.sample(valid_indices, min(SAMPLES_PER_DOMAIN, len(valid_indices)))

    prefixes = []
    for idx, i in enumerate(tqdm(selected, desc="Scientific Abstracts")):
        abstract = ds[i]["abstract"].strip()
        prefix = truncate_to_tokens(abstract, 80)
        human_continuation = abstract[len(prefix):].strip()
        instruction = extract_topic_from_abstract(abstract)

        prefixes.append({
            "id": idx,
            "prefix": prefix,
            "instruction": instruction,
            "human_continuation": human_continuation,
            "prefix_char_len": len(prefix),
            "prefix_token_count": count_tokens(prefix),
            "source_meta": {
                "dataset_index": i,
            },
        })

    return {
        "domain": "scientific_abstracts",
        "dataset_id": "ccdv/arxiv-summarization",
        "num_prefixes": len(prefixes),
        "prefixes": prefixes,
    }


def prepare_creative_fiction():
    """WritingPrompts: extract ~100 token prefixes from story field."""
    print("\n=== Creative Fiction (WritingPrompts) ===")
    ds = load_dataset("euclaise/writingprompts", split="train")

    random.seed(SEED)
    valid_indices = [i for i in range(len(ds)) if len(ds[i]["story"].strip()) > 600]
    selected = random.sample(valid_indices, min(SAMPLES_PER_DOMAIN, len(valid_indices)))

    prefixes = []
    for idx, i in enumerate(tqdm(selected, desc="Creative Fiction")):
        story = ds[i]["story"].strip()
        prompt = ds[i]["prompt"].strip()
        prefix = truncate_to_tokens(story, 100)
        human_continuation = story[len(prefix):].strip()
        instruction = prompt  # Use the Reddit writing prompt directly

        prefixes.append({
            "id": idx,
            "prefix": prefix,
            "instruction": instruction,
            "human_continuation": human_continuation,
            "prefix_char_len": len(prefix),
            "prefix_token_count": count_tokens(prefix),
            "source_meta": {
                "dataset_index": i,
                "original_prompt": prompt,
            },
        })

    return {
        "domain": "creative_fiction",
        "dataset_id": "euclaise/writingprompts",
        "num_prefixes": len(prefixes),
        "prefixes": prefixes,
    }


def prepare_code_python():
    """HumanEval: use prompt field directly as prefix (function signature + docstring)."""
    print("\n=== Code - Python (HumanEval) ===")
    ds = load_dataset("openai/openai_humaneval", split="test")

    random.seed(SEED)
    all_indices = list(range(len(ds)))  # 164 total
    selected = random.sample(all_indices, min(SAMPLES_PER_DOMAIN, len(all_indices)))

    prefixes = []
    for idx, i in enumerate(tqdm(selected, desc="Code (Python)")):
        prompt = ds[i]["prompt"]  # Function signature + docstring
        canonical_solution = ds[i]["canonical_solution"]
        entry_point = ds[i]["entry_point"]
        docstring = extract_docstring(prompt)
        instruction = (
            f"Write a Python function called `{entry_point}` "
            f"that does the following: {docstring}"
        )

        prefixes.append({
            "id": idx,
            "prefix": prompt,
            "instruction": instruction,
            "human_continuation": canonical_solution,
            "prefix_char_len": len(prompt),
            "prefix_token_count": count_tokens(prompt),
            "source_meta": {
                "dataset_index": i,
                "entry_point": entry_point,
                "task_id": ds[i].get("task_id", ""),
            },
        })

    return {
        "domain": "code_python",
        "dataset_id": "openai/openai_humaneval",
        "num_prefixes": len(prefixes),
        "prefixes": prefixes,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    preparers = [
        ("college_essays", prepare_college_essays),
        ("news_articles", prepare_news_articles),
        ("scientific_abstracts", prepare_scientific_abstracts),
        ("creative_fiction", prepare_creative_fiction),
        ("code_python", prepare_code_python),
    ]

    print("=" * 60)
    print("Alignment Watermark — Prefix Extraction")
    print("=" * 60)

    for domain_name, prepare_fn in preparers:
        data = prepare_fn()
        output_path = OUTPUT_DIR / f"{domain_name}.json"
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  Saved {data['num_prefixes']} prefixes to {output_path}")

        # Print statistics
        char_lens = [p["prefix_char_len"] for p in data["prefixes"]]
        token_counts = [p["prefix_token_count"] for p in data["prefixes"]]
        print(f"  Prefix stats: avg {sum(char_lens)/len(char_lens):.0f} chars, "
              f"avg {sum(token_counts)/len(token_counts):.0f} tokens, "
              f"range [{min(token_counts)}-{max(token_counts)}] tokens")

    print("\n" + "=" * 60)
    print("Done! All prefix files saved to data/prefixes/")
    print("=" * 60)


if __name__ == "__main__":
    main()
