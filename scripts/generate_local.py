"""
Generate text completions using Llama-3.1-70B (base) and Llama-3.1-70B-Instruct
via vLLM local inference on 2x A40 GPUs.

For each of the 5 domains × 30 prefixes:
  - Base model:    prefix → text completion (continuation)
  - Instruct model: instruction → chat completion (instruction following)

Total: 5 domains × 30 samples × 2 models = 300 generations.

Usage:
    uv run python scripts/generate.py
    uv run python scripts/generate.py --model base        # only base
    uv run python scripts/generate.py --model instruct    # only instruct
    uv run python scripts/generate.py --domain news_articles  # single domain
"""

import argparse
import json
import re
from pathlib import Path

import yaml
from vllm import LLM, SamplingParams

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "generation_config.yaml"
PREFIXES_DIR = PROJECT_ROOT / "data" / "prefixes"
GENERATIONS_DIR = PROJECT_ROOT / "data" / "generations"

DOMAINS = [
    "college_essays",
    "news_articles",
    "scientific_abstracts",
    "creative_fiction",
    "code_python",
]

# System prompts for instruct model (per domain)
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


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def load_prefixes(domain: str) -> dict:
    path = PREFIXES_DIR / f"{domain}.json"
    with open(path) as f:
        return json.load(f)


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


def build_chat_prompt(instruction: str, domain: str) -> str:
    """Build a chat-formatted prompt for the instruct model using Llama 3.1 template."""
    system = SYSTEM_PROMPTS[domain]
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        f"{system}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{instruction}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def load_model(model_id: str, config: dict) -> LLM:
    """Load a model with vLLM."""
    inf = config["inference"]
    print(f"\nLoading model: {model_id}")
    # print(f"  tensor_parallel_size={inf['tensor_parallel_size']}, "
    #       f"quantization={inf['quantization']}, dtype={inf['dtype']}")

    llm = LLM(
        model=model_id,
        tensor_parallel_size=inf["tensor_parallel_size"],
        gpu_memory_utilization=inf["gpu_memory_utilization"],
        # quantization=inf["quantization"],
        dtype=inf["dtype"],
        seed=config["seed"],
        trust_remote_code=True,
    )
    return llm


def generate_for_domain(
    llm: LLM,
    prefix_data: dict,
    domain: str,
    model_type: str,
    model_id: str,
    max_tokens: int,
    config: dict,
) -> list[dict]:
    """Generate completions for all prefixes in a domain using vLLM batch inference."""
    gen_params = config["generation"]

    sampling_params = SamplingParams(
        temperature=gen_params["temperature"],
        top_p=gen_params["top_p"],
        repetition_penalty=gen_params["repetition_penalty"],
        max_tokens=max_tokens,
        seed=config["seed"],
    )

    prefixes = prefix_data["prefixes"]

    # Build prompts
    if model_type == "base":
        prompts = [entry["prefix"] for entry in prefixes]
    else:
        prompts = [
            build_chat_prompt(entry["instruction"], domain)
            for entry in prefixes
        ]

    # Run batch generation
    print(f"  Generating {len(prompts)} samples for {domain} [{model_type}]...")
    outputs = llm.generate(prompts, sampling_params)

    # Process results
    generations = []
    for entry, output in zip(prefixes, outputs):
        raw_text = output.outputs[0].text
        processed_text = truncate_to_complete_sentence(raw_text)
        is_degenerate = detect_degenerate(raw_text)

        generation = {
            "id": entry["id"],
            "domain": domain,
            "model_type": model_type,
            "model_id": model_id,
            "raw_text": raw_text,
            "processed_text": processed_text,
            "is_degenerate": is_degenerate,
            "finish_reason": output.outputs[0].finish_reason,
            "usage": {
                "prompt_tokens": len(output.prompt_token_ids),
                "completion_tokens": len(output.outputs[0].token_ids),
            },
            "prefix_used": entry["prefix"] if model_type == "base" else None,
            "instruction_used": entry["instruction"] if model_type == "instruct" else None,
        }
        generations.append(generation)

    return generations


def run_generation(config: dict, domains: list[str], model_types: list[str]):
    """Run generation for specified domains and model types."""
    models = config["models"]

    for model_type in model_types:
        model_id = models[model_type]
        model_dir_name = (
            "llama3.1-70b-base" if model_type == "base" else "llama3.1-70b-instruct"
        )

        # Load model once, run all domains
        llm = load_model(model_id, config)

        total_degenerate = 0

        for domain in domains:
            prefix_data = load_prefixes(domain)
            max_tokens = config["output_tokens"][domain]

            generations = generate_for_domain(
                llm, prefix_data, domain, model_type, model_id, max_tokens, config
            )

            degenerate_count = sum(1 for g in generations if g.get("is_degenerate", False))
            total_degenerate += degenerate_count

            # Save results
            output_dir = GENERATIONS_DIR / model_dir_name
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"{domain}.json"

            output_data = {
                "domain": domain,
                "model_type": model_type,
                "model_id": model_id,
                "generation_params": {
                    "temperature": config["generation"]["temperature"],
                    "top_p": config["generation"]["top_p"],
                    "max_tokens": max_tokens,
                },
                "num_generations": len(generations),
                "num_degenerate": degenerate_count,
                "generations": generations,
            }
            with open(output_path, "w") as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            print(f"  Saved {len(generations)} generations to {output_path}")

        if total_degenerate > 0:
            print(f"  Warning: {total_degenerate} degenerate outputs for {model_type}")

        # Free GPU memory before loading next model
        del llm


def main():
    parser = argparse.ArgumentParser(
        description="Generate text completions via vLLM (local inference)"
    )
    parser.add_argument(
        "--model",
        choices=["base", "instruct", "both"],
        default="both",
        help="Which model variant to run (default: both)",
    )
    parser.add_argument(
        "--domain",
        choices=DOMAINS + ["all"],
        default="all",
        help="Which domain to run (default: all)",
    )
    args = parser.parse_args()

    config = load_config()

    domains = DOMAINS if args.domain == "all" else [args.domain]
    model_types = (
        ["base", "instruct"] if args.model == "both" else [args.model]
    )

    print("=" * 60)
    print("Alignment Watermark — Text Generation (Local vLLM)")
    print("=" * 60)
    print(f"Models:  {', '.join(model_types)}")
    print(f"Domains: {', '.join(domains)}")
    print(f"Base model:     {config['models']['base']}")
    print(f"Instruct model: {config['models']['instruct']}")
    print(f"Params:  temp={config['generation']['temperature']}, "
          f"top_p={config['generation']['top_p']}")
    # print(f"GPUs:    {config['inference']['tensor_parallel_size']}x "
    #       f"(quantization={config['inference']['quantization']})")
    total = len(domains) * 30 * len(model_types)
    print(f"Total generations: {total}")
    print("=" * 60)

    run_generation(config, domains, model_types)

    print("\n" + "=" * 60)
    print("Done! Generations saved to data/generations/")
    print("=" * 60)


if __name__ == "__main__":
    main()
