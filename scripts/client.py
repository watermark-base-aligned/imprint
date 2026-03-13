"""
Client for the persistent Modal vLLM server. Supports three modes:

1. Batch mode (--batch):     Process all 30 prefixes for a domain, save results
2. Single prompt (--prompt):  Send one prompt, print the result
3. Interactive REPL (default): Send prompts interactively

Prerequisites:
    Deploy the server first:
        uv run modal deploy scripts/server.py

Usage:
    # Batch mode — all domains
    uv run python scripts/client.py --model base --batch
    uv run python scripts/client.py --model instruct --batch --domain news_articles
    uv run python scripts/client.py --model instruct --batch --system-prompt

    # Single prompt
    uv run python scripts/client.py --model base --prompt "The quick brown fox"
    uv run python scripts/client.py --model instruct --prompt "Write an essay about climate change"

    # Interactive REPL
    uv run python scripts/client.py --model base
    uv run python scripts/client.py --model instruct
"""

import argparse
import json
import sys
import time
from pathlib import Path

import modal

from helpers import (
    DOMAINS,
    GENERATIONS_DIR,
    MODEL_DIRS,
    PLAYGROUND_DIR,
    SYSTEM_PROMPTS,
    detect_degenerate,
    load_config,
    load_prefixes,
    truncate_to_complete_sentence,
)

# Modal app name must match the one in server.py
MODAL_APP_NAME = "alignment-watermark-server"

# HuggingFace model IDs (duplicated here to avoid importing server.py)
MODELS = {
    "base": "meta-llama/Llama-3.1-70B",
    "instruct": "meta-llama/Llama-3.1-70B-Instruct",
}


def get_server(model_type: str):
    """Look up the deployed LlamaServer and create an instance for the given model."""
    LlamaServer = modal.Cls.from_name(MODAL_APP_NAME, "LlamaServer")
    model_id = MODELS[model_type]
    return LlamaServer(model_id=model_id), model_id


# ---------------------------------------------------------------------------
# Batch mode
# ---------------------------------------------------------------------------
def run_batch(
    server,
    model_type: str,
    model_id: str,
    config: dict,
    domains: list[str],
    use_system_prompt: bool,
):
    """Process all prefixes for the given domains and save results."""
    gen_params = config["generation"]
    model_dir = MODEL_DIRS[model_type]

    temperature = gen_params["temperature"]
    top_p = gen_params["top_p"]

    total_generated = 0
    total_degenerate = 0

    for domain in domains:
        prefix_data = load_prefixes(domain)
        prefixes = prefix_data["prefixes"]
        max_tokens = config["output_tokens"][domain]

        print(f"  Generating {len(prefixes)} samples for {domain} [{model_type}]...")
        start = time.time()

        if model_type == "base":
            prompts = [entry["prefix"] for entry in prefixes]
            results = server.generate_batch.remote(
                prompts=prompts,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        else:
            instructions = [entry["instruction"] for entry in prefixes]
            system_prompt = SYSTEM_PROMPTS.get(domain) if use_system_prompt else None
            results = server.generate_chat_batch.remote(
                instructions=instructions,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                system_prompt=system_prompt,
            )

        elapsed = time.time() - start
        print(f"  Done in {elapsed:.1f}s")

        # Post-process and build output
        generations = []
        degenerate_count = 0
        for entry, result in zip(prefixes, results):
            raw_text = result["raw_text"]
            processed_text = truncate_to_complete_sentence(raw_text)
            is_degenerate = detect_degenerate(raw_text)
            if is_degenerate:
                degenerate_count += 1

            generation = {
                "id": entry["id"],
                "domain": domain,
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

        # Save in the same format as generate_local.py / generate_api.py
        output_dir = GENERATIONS_DIR / model_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{domain}.json"

        output_data = {
            "domain": domain,
            "model_type": model_type,
            "model_id": model_id,
            "generation_params": {
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            },
            "num_generations": len(generations),
            "num_degenerate": degenerate_count,
            "generations": generations,
        }
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"  Saved {len(generations)} generations to {output_path}")

        total_generated += len(generations)
        total_degenerate += degenerate_count

    print(f"\nTotal: {total_generated} generations, {total_degenerate} degenerate")


# ---------------------------------------------------------------------------
# Single prompt mode
# ---------------------------------------------------------------------------
def run_single_prompt(
    server,
    model_type: str,
    model_id: str,
    text: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
):
    """Send a single prompt and print the result."""
    print(f"\nSending to {model_id}...")
    start = time.time()

    if model_type == "base":
        result = server.generate.remote(
            prompt=text,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    else:
        result = server.generate_chat.remote(
            instruction=text,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    elapsed = time.time() - start

    tokens = result["completion_tokens"]
    tok_per_sec = tokens / elapsed if elapsed > 0 else 0
    is_degen = detect_degenerate(result["raw_text"])

    print(f"\n{'─' * 50}")
    stats = (
        f"{tokens} tokens | {elapsed:.1f}s | {tok_per_sec:.1f} tok/s | "
        f"finish: {result['finish_reason']}"
    )
    if is_degen:
        stats += " | DEGENERATE"
    print(f"[{stats}]")
    print(f"{'─' * 50}")
    print(result["raw_text"])
    print(f"{'─' * 50}")


# ---------------------------------------------------------------------------
# Interactive REPL
# ---------------------------------------------------------------------------
def print_help():
    print("""
Commands:
  /set temperature <val>   Set sampling temperature (e.g., /set temperature 0.7)
  /set top_p <val>         Set top-p sampling (e.g., /set top_p 0.9)
  /set max_tokens <val>    Set max output tokens (e.g., /set max_tokens 200)
  /params                  Show current generation parameters
  /model                   Show which model is being used
  /prefix <domain> <id>    Load a prefix from data/prefixes/ as the prompt
                           Domains: college_essays, news_articles,
                           scientific_abstracts, creative_fiction, code_python
  /raw <text>              Send text as raw completion (no chat template)
  /chat <text>             Send text with chat template wrapping
  /save [filename]         Save last generation to data/playground/
  /help                    Show this help message
  /quit                    Exit

Multiline input:
  Type \"\"\" on a line by itself to start/end multiline input.

Default behavior:
  - Base model:    your input is sent as raw text (continuation)
  - Instruct model: your input is wrapped in chat template by the server
""")


def read_multiline() -> str:
    lines = []
    while True:
        try:
            line = input("... ")
        except (EOFError, KeyboardInterrupt):
            print()
            return ""
        if line.strip() == '"""':
            break
        lines.append(line)
    return "\n".join(lines)


def append_to_json_file(path: Path, entry: dict):
    if path.exists():
        with open(path) as f:
            data = json.load(f)
    else:
        data = []
    data.append(entry)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def run_interactive(
    server,
    model_type: str,
    model_id: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
):
    """Interactive REPL for sending prompts to the Modal server."""
    state = {
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "last_result": None,
    }

    print("Type /help for commands.\n")

    while True:
        try:
            label = f"[{model_type}]"
            line = input(f"{label} >>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not line:
            continue

        # Multiline input
        if line == '"""':
            line = read_multiline()
            if not line:
                continue

        force_raw = False
        force_chat = False

        # Handle commands
        if line.startswith("/"):
            parts = line.split(None, 1)
            cmd = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ""

            if cmd in ("/quit", "/exit"):
                print("Exiting.")
                break

            elif cmd == "/help":
                print_help()
                continue

            elif cmd == "/model":
                print(f"\nModel: {model_type} ({model_id})")
                continue

            elif cmd == "/params":
                print(f"\n  temperature: {state['temperature']}")
                print(f"  top_p:       {state['top_p']}")
                print(f"  max_tokens:  {state['max_tokens']}")
                print(f"  model:       {model_type} ({model_id})")
                continue

            elif cmd == "/set":
                set_parts = arg.split(None, 1)
                if len(set_parts) != 2:
                    print("Usage: /set <param> <value>")
                    print("Params: temperature, top_p, max_tokens")
                    continue
                param, val = set_parts
                param = param.lower()
                if param == "temperature":
                    state["temperature"] = float(val)
                    print(f"  temperature = {state['temperature']}")
                elif param == "top_p":
                    state["top_p"] = float(val)
                    print(f"  top_p = {state['top_p']}")
                elif param == "max_tokens":
                    state["max_tokens"] = int(val)
                    print(f"  max_tokens = {state['max_tokens']}")
                else:
                    print(f"Unknown parameter: {param}")
                continue

            elif cmd == "/prefix":
                prefix_parts = arg.split()
                if len(prefix_parts) != 2:
                    print("Usage: /prefix <domain> <id>")
                    print(f"Domains: {', '.join(DOMAINS)}")
                    continue
                domain, idx = prefix_parts[0], int(prefix_parts[1])
                if domain not in DOMAINS:
                    print(f"Unknown domain: {domain}")
                    continue
                prefix_data = load_prefixes(domain)
                prefixes = prefix_data["prefixes"]
                if idx < 0 or idx >= len(prefixes):
                    print(f"Index out of range. Available: 0-{len(prefixes) - 1}")
                    continue
                entry = prefixes[idx]
                if model_type == "base":
                    line = entry["prefix"]
                    print(f"\nLoaded prefix #{idx} from {domain} (raw prefix)")
                else:
                    line = entry["instruction"]
                    print(f"\nLoaded prefix #{idx} from {domain} (instruction)")

            elif cmd == "/raw":
                if not arg:
                    print("Usage: /raw <text>")
                    continue
                line = arg
                force_raw = True

            elif cmd == "/chat":
                if not arg:
                    print("Usage: /chat <text>")
                    continue
                line = arg
                force_chat = True

            elif cmd == "/save":
                last = state.get("last_result")
                if not last:
                    print("No generation to save yet.")
                    continue
                PLAYGROUND_DIR.mkdir(parents=True, exist_ok=True)
                filename = arg.strip() if arg.strip() else f"playground_{int(time.time())}.json"
                if not filename.endswith(".json"):
                    filename += ".json"
                path = PLAYGROUND_DIR / filename
                append_to_json_file(path, last)
                print(f"Saved to {path}")
                continue

            else:
                print(f"Unknown command: {cmd}")
                print("Type /help for available commands.")
                continue

        # Generate via Modal .remote()
        try:
            print(f"\nSending to {model_id}...")
            start = time.time()

            use_chat = force_chat or (model_type == "instruct" and not force_raw)
            if use_chat:
                result = server.generate_chat.remote(
                    instruction=line,
                    max_tokens=state["max_tokens"],
                    temperature=state["temperature"],
                    top_p=state["top_p"],
                )
            else:
                result = server.generate.remote(
                    prompt=line,
                    max_tokens=state["max_tokens"],
                    temperature=state["temperature"],
                    top_p=state["top_p"],
                )

            elapsed = time.time() - start

            tokens = result["completion_tokens"]
            tok_per_sec = tokens / elapsed if elapsed > 0 else 0
            is_degen = detect_degenerate(result["raw_text"])

            print(f"\n{'─' * 50}")
            stats = (
                f"{tokens} tokens | {elapsed:.1f}s | {tok_per_sec:.1f} tok/s | "
                f"finish: {result['finish_reason']}"
            )
            if is_degen:
                stats += " | DEGENERATE"
            print(f"[{stats}]")
            print(f"{'─' * 50}")
            print(result["raw_text"])
            print(f"{'─' * 50}")

            # Store for /save
            state["last_result"] = {
                "model_type": model_type,
                "model_id": model_id,
                "user_input": line,
                "raw_text": result["raw_text"],
                "processed_text": truncate_to_complete_sentence(result["raw_text"]),
                "is_degenerate": is_degen,
                "finish_reason": result["finish_reason"],
                "usage": {
                    "prompt_tokens": result["prompt_tokens"],
                    "completion_tokens": result["completion_tokens"],
                },
                "params": {
                    "temperature": state["temperature"],
                    "top_p": state["top_p"],
                    "max_tokens": state["max_tokens"],
                },
                "elapsed_seconds": round(elapsed, 2),
            }

        except KeyboardInterrupt:
            print("\nGeneration interrupted.")
            continue
        except Exception as e:
            print(f"\nError during generation: {e}")
            continue


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Client for the persistent Modal vLLM server"
    )
    parser.add_argument(
        "--model",
        choices=["base", "instruct"],
        required=True,
        help="Which model variant to use",
    )

    # Mode selection
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--batch",
        action="store_true",
        help="Batch mode: process all prefixes for a domain",
    )
    mode.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single prompt mode: send one prompt and exit",
    )

    # Batch options
    parser.add_argument(
        "--domain",
        choices=DOMAINS + ["all"],
        default="all",
        help="Domain to process in batch mode (default: all)",
    )
    parser.add_argument(
        "--system-prompt",
        action="store_true",
        help="Use domain-specific system prompts (instruct model only)",
    )

    # Generation parameter overrides
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)

    args = parser.parse_args()

    # Load config for defaults
    config = load_config()
    gen_params = config["generation"]

    # Resolve generation params (CLI overrides > config)
    temperature = args.temperature if args.temperature is not None else gen_params["temperature"]
    top_p = args.top_p if args.top_p is not None else gen_params["top_p"]
    max_tokens = args.max_tokens if args.max_tokens is not None else 400

    # Look up the deployed server
    print(f"Connecting to Modal app '{MODAL_APP_NAME}'...")
    try:
        server, model_id = get_server(args.model)
        print(f"Connected. Model: {args.model} ({model_id})")
    except Exception as e:
        print(f"Error: Could not connect to deployed server.")
        print(f"  {e}")
        print(f"\nDeploy the server first:")
        print(f"  uv run modal deploy scripts/server.py")
        sys.exit(1)

    # Dispatch to the appropriate mode
    if args.batch:
        domains = DOMAINS if args.domain == "all" else [args.domain]

        print()
        print("=" * 60)
        print("Batch Generation via Modal Server")
        print("=" * 60)
        print(f"  Model:      {args.model} ({model_id})")
        print(f"  Domains:    {', '.join(domains)}")
        print(f"  Params:     temp={temperature}, top_p={top_p}")
        if args.system_prompt:
            print(f"  System prompt: enabled")
        total = len(domains) * 30
        print(f"  Total samples: {total}")
        print("=" * 60)
        print()

        run_batch(server, args.model, model_id, config, domains, args.system_prompt)

    elif args.prompt:
        run_single_prompt(
            server, args.model, model_id,
            args.prompt, max_tokens, temperature, top_p,
        )

    else:
        # Interactive REPL
        print()
        print("=" * 50)
        print("Llama 3.1 70B — Interactive REPL (Modal Server)")
        print("=" * 50)
        print(f"  Model:       {args.model} ({model_id})")
        print(f"  temperature: {temperature}")
        print(f"  top_p:       {top_p}")
        print(f"  max_tokens:  {max_tokens}")
        print("=" * 50)

        run_interactive(
            server, args.model, model_id,
            max_tokens, temperature, top_p,
        )


if __name__ == "__main__":
    main()
