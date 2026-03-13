"""
Generate text completions using Llama-3.1-70B (base) and Llama-3.1-70B-Instruct
via Modal serverless GPU inference.

Runs full-precision BF16 models on 2x A100-80GB GPUs (160GB total) — no quantization
needed. This is ideal for the experiment since we study distributional properties.

For each of the 5 domains × 30 prefixes:
  - Base model:    prefix → text completion (continuation)
  - Instruct model: instruction → chat completion (instruction following)

Total: 5 domains × 30 samples × 2 models = 300 generations.

Prerequisites:
    pip install modal
    modal setup          # authenticate (opens browser)

Usage:
    uv run modal run scripts/generate_api.py
    uv run modal run scripts/generate_api.py --model base
    uv run modal run scripts/generate_api.py --model instruct
    uv run modal run scripts/generate_api.py --domain news_articles
"""

import json
import re
from pathlib import Path

import modal
import yaml

# ---------------------------------------------------------------------------
# Modal app & container image
# ---------------------------------------------------------------------------
VLLM_IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm>=0.6.0", "torch", "huggingface-hub", "torch-c-dlpack-ext")
)

app = modal.App("alignment-watermark")

# HuggingFace model IDs — full precision, no quantization
MODELS = {
    "base": "meta-llama/Llama-3.1-70B",
    "instruct": "meta-llama/Llama-3.1-70B-Instruct",
}

DOMAINS = [
    "college_essays",
    "news_articles",
    "scientific_abstracts",
    "creative_fiction",
    "code_python",
]


# ---------------------------------------------------------------------------
# Helper functions (used both locally and remotely)
# ---------------------------------------------------------------------------
def build_chat_prompt(instruction: str) -> str:
    """Build a chat-formatted prompt for the instruct model using Llama 3.1 template."""
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{instruction}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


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


# ---------------------------------------------------------------------------
# Modal remote class — runs on GPU
# ---------------------------------------------------------------------------
@app.cls(
    image=VLLM_IMAGE,
    gpu="A100-80GB:2",
    timeout=1800,
    scaledown_window=300,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
class LlamaGenerator:
    """Loads a vLLM model on Modal GPUs and generates completions in batch."""

    model_id: str = modal.parameter()

    @modal.enter()
    def load_model(self):
        from vllm import LLM
        print(f"Loading model: {self.model_id}")
        self.llm = LLM(
            model=self.model_id,
            tensor_parallel_size=2,
            gpu_memory_utilization=0.90,
            dtype="auto",
            seed=42,
            max_model_len=8192,  # Reduce from default 131k to fit KV cache
        )
        print("Model loaded.")

    @modal.method()
    def generate_batch(
        self,
        prompts: list[str],
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> list[dict]:
        """Run batch generation and return results."""
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=42,
        )

        outputs = self.llm.generate(prompts, sampling_params)

        results = []
        for output in outputs:
            raw_text = output.outputs[0].text
            results.append({
                "raw_text": raw_text,
                "finish_reason": output.outputs[0].finish_reason,
                "prompt_tokens": len(output.prompt_token_ids),
                "completion_tokens": len(output.outputs[0].token_ids),
            })
        return results


# ---------------------------------------------------------------------------
# Local orchestration — runs on your machine
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "generation_config.yaml"
PREFIXES_DIR = PROJECT_ROOT / "data" / "prefixes"
GENERATIONS_DIR = PROJECT_ROOT / "data" / "generations"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def load_prefixes(domain: str) -> dict:
    path = PREFIXES_DIR / f"{domain}.json"
    with open(path) as f:
        return json.load(f)


@app.local_entrypoint()
def main(
    model: str = "both",
    domain: str = "all",
    raw_prompt: bool = False,
):
    config = load_config()
    gen_params = config["generation"]
    temperature = gen_params["temperature"]
    top_p = gen_params["top_p"]

    domains = DOMAINS if domain == "all" else [domain]
    model_types = ["base", "instruct"] if model == "both" else [model]

    print("=" * 60)
    print("Alignment Watermark — Text Generation (Modal)")
    print("=" * 60)
    print(f"Models:  {', '.join(model_types)}")
    print(f"Domains: {', '.join(domains)}")
    print(f"Base model:     {MODELS['base']} (full BF16)")
    print(f"Instruct model: {MODELS['instruct']} (full BF16)")
    print(f"GPU:     2x A100-80GB (160GB total)")
    print(f"Params:  temp={temperature}, top_p={top_p}")
    if raw_prompt:
        print("Mode:    raw prompt (no chat template for instruct model)")
    total = len(domains) * 30 * len(model_types)
    print(f"Total generations: {total}")
    print("=" * 60)

    for model_type in model_types:
        model_id = MODELS[model_type]
        model_dir_name = (
            "llama3.1-70b-base" if model_type == "base" else "llama3.1-70b-instruct"
        )

        # Spawn the remote model
        generator = LlamaGenerator(model_id=model_id)

        for dom in domains:
            prefix_data = load_prefixes(dom)
            max_tokens = config["output_tokens"][dom]
            prefixes = prefix_data["prefixes"]

            # Build prompts
            if model_type == "base":
                prompts = [entry["prefix"] for entry in prefixes]
            elif raw_prompt:
                prompts = [entry["instruction"] for entry in prefixes]
            else:
                prompts = [
                    build_chat_prompt(entry["instruction"])
                    for entry in prefixes
                ]

            print(f"\n  Generating {len(prompts)} samples for {dom} [{model_type}]...")

            # Call Modal remote function
            results = generator.generate_batch.remote(
                prompts=prompts,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )

            # Process and save results
            generations = []
            num_degenerate = 0
            for entry, result in zip(prefixes, results):
                raw_text = result["raw_text"]
                processed_text = truncate_to_complete_sentence(raw_text)
                is_degenerate = detect_degenerate(raw_text)
                if is_degenerate:
                    num_degenerate += 1

                generation = {
                    "id": entry["id"],
                    "domain": dom,
                    "model_type": model_type,
                    "model_id": model_id,
                    "raw_text": raw_text,
                    "processed_text": processed_text,
                    "is_degenerate": is_degenerate,
                    "finish_reason": result["finish_reason"],
                    "usage": {
                        "prompt_tokens": result["prompt_tokens"],
                        "completion_tokens": result["completion_tokens"],
                    },
                    "prefix_used": entry["prefix"] if model_type == "base" else None,
                    "instruction_used": entry["instruction"] if model_type == "instruct" else None,
                }
                generations.append(generation)

            # Save locally
            output_dir = GENERATIONS_DIR / model_dir_name
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"{dom}.json"

            output_data = {
                "domain": dom,
                "model_type": model_type,
                "model_id": model_id,
                "generation_params": {
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_tokens": max_tokens,
                },
                "num_generations": len(generations),
                "num_degenerate": num_degenerate,
                "generations": generations,
            }
            with open(output_path, "w") as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            print(f"  Saved {len(generations)} generations to {output_path}")

            if num_degenerate > 0:
                print(f"  Warning: {num_degenerate} degenerate outputs")

    print("\n" + "=" * 60)
    print("Done! Generations saved to data/generations/")
    print("=" * 60)
