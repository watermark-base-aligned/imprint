"""
Interactive playground for Llama-3.1-70B base and instruct models via Modal.

Launches a REPL that sends prompts to a Modal container running vLLM on 2x A100-80GB.
The model stays warm between prompts (scaledown_window=300s).

Usage:
    # Interactive REPL
    uv run modal run scripts/playground.py
    uv run modal run scripts/playground.py --model instruct
    uv run modal run scripts/playground.py --model base --temperature 0.7

    # Single prompt (run once and exit)
    uv run modal run scripts/playground.py --prompt "Write an essay about climate change"
    uv run modal run scripts/playground.py --model instruct --prompt "Explain gravity"
    uv run modal run scripts/playground.py --model instruct --prompt "Explain gravity" --raw-prompt
    uv run modal run scripts/playground.py --model base --prompt "The quick brown fox" --max-tokens 200
    uv run modal run scripts/playground.py --prompt "Write an essay" --output results.json
"""

import json
import re
import time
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

app = modal.App("alignment-watermark-playground")

# Official Meta models — full precision BF16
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
# Helper functions (reused from generate_api.py)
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
    scaledown_window=600,  # 10 min idle timeout for interactive use
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
class LlamaPlayground:
    """Loads a vLLM model on Modal GPUs and generates completions interactively."""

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
            max_model_len=8192,
        )
        print("Model loaded.")

    @modal.method()
    def generate(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> dict:
        """Run single-prompt generation and return results."""
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=42,
        )

        outputs = self.llm.generate([prompt], sampling_params)
        output = outputs[0]
        raw_text = output.outputs[0].text

        return {
            "raw_text": raw_text,
            "finish_reason": output.outputs[0].finish_reason,
            "prompt_tokens": len(output.prompt_token_ids),
            "completion_tokens": len(output.outputs[0].token_ids),
        }


# ---------------------------------------------------------------------------
# Local orchestration — runs on your machine
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "generation_config.yaml"
PREFIXES_DIR = PROJECT_ROOT / "data" / "prefixes"
PLAYGROUND_DIR = PROJECT_ROOT / "data" / "playground"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def append_to_json_file(path: Path, entry: dict):
    """Append an entry to a JSON file containing a list. Creates the file if it doesn't exist."""
    if path.exists():
        with open(path) as f:
            data = json.load(f)
    else:
        data = []
    data.append(entry)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_prefixes(domain: str) -> dict:
    path = PREFIXES_DIR / f"{domain}.json"
    with open(path) as f:
        return json.load(f)


def print_prompt(prompt: str, model_id: str):
    """Print the full prompt that will be sent to the model."""
    print(f"\n{'═' * 50}")
    print("PROMPT")
    print(f"{'═' * 50}")
    print(prompt)
    print(f"{'═' * 50}")
    print(f"Sending to {model_id}...")


def print_result(result: dict, elapsed: float):
    """Print generation output with stats."""
    tokens = result["completion_tokens"]
    tok_per_sec = tokens / elapsed if elapsed > 0 else 0
    is_degenerate = detect_degenerate(result["raw_text"])

    print(f"\n{'─' * 50}")
    stats = (
        f"{tokens} tokens | {elapsed:.1f}s | {tok_per_sec:.1f} tok/s | "
        f"finish: {result['finish_reason']}"
    )
    if is_degenerate:
        stats += " | DEGENERATE"
    print(f"[{stats}]")
    print(f"{'─' * 50}")
    print(result["raw_text"])
    print(f"{'─' * 50}")


def print_help():
    """Print available REPL commands."""
    print("""
Commands:
  /swap                    Switch between base and instruct models
  /set temperature <val>   Set sampling temperature (e.g., /set temperature 0.7)
  /set top_p <val>         Set top-p sampling (e.g., /set top_p 0.9)
  /set max_tokens <val>    Set max output tokens (e.g., /set max_tokens 200)
  /params                  Show current generation parameters
  /model                   Show which model is loaded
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
  - Instruct model: your input is wrapped in Llama 3.1 chat template
""")


def handle_command(line: str, state: dict) -> str | None:
    """Handle a /command. Returns a prompt string to generate, or None."""
    parts = line.split(None, 1)
    cmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""

    if cmd == "/quit" or cmd == "/exit":
        raise SystemExit

    elif cmd == "/help":
        print_help()

    elif cmd == "/swap":
        old_type = state["model_type"]
        new_type = "instruct" if old_type == "base" else "base"
        new_id = MODELS[new_type]
        print(f"\nSwapping from {old_type} to {new_type} ({new_id})...")
        print("This will spawn a new Modal container (~60-120s cold start).")
        state["model_type"] = new_type
        state["model_id"] = new_id
        state["generator"] = LlamaPlayground(model_id=new_id)
        print(f"Model set to: {new_type} ({new_id})")
        print("(Container will start on next prompt.)")

    elif cmd == "/model":
        print(f"\nModel: {state['model_type']} ({state['model_id']})")

    elif cmd == "/params":
        print(f"\n  temperature: {state['temperature']}")
        print(f"  top_p:       {state['top_p']}")
        print(f"  max_tokens:  {state['max_tokens']}")
        print(f"  model:       {state['model_type']} ({state['model_id']})")

    elif cmd == "/set":
        set_parts = arg.split(None, 1)
        if len(set_parts) != 2:
            print("Usage: /set <param> <value>")
            print("Params: temperature, top_p, max_tokens")
            return None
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
            print("Params: temperature, top_p, max_tokens")

    elif cmd == "/prefix":
        prefix_parts = arg.split()
        if len(prefix_parts) != 2:
            print("Usage: /prefix <domain> <id>")
            print(f"Domains: {', '.join(DOMAINS)}")
            return None
        domain, idx = prefix_parts[0], int(prefix_parts[1])
        if domain not in DOMAINS:
            print(f"Unknown domain: {domain}")
            print(f"Domains: {', '.join(DOMAINS)}")
            return None
        prefix_data = load_prefixes(domain)
        prefixes = prefix_data["prefixes"]
        if idx < 0 or idx >= len(prefixes):
            print(f"Index out of range. Available: 0-{len(prefixes) - 1}")
            return None
        entry = prefixes[idx]
        if state["model_type"] == "base":
            prompt = entry["prefix"]
            print(f"\nLoaded prefix #{idx} from {domain} (raw prefix)")
        else:
            prompt = entry["instruction"]
            print(f"\nLoaded prefix #{idx} from {domain} (instruction)")
        return prompt

    elif cmd == "/raw":
        if not arg:
            print("Usage: /raw <text>")
            return None
        # Return raw text — caller will skip chat template
        state["_force_raw"] = True
        return arg

    elif cmd == "/chat":
        if not arg:
            print("Usage: /chat <text>")
            return None
        # Return text — caller will force chat template
        state["_force_chat"] = True
        return arg

    elif cmd == "/save":
        last = state.get("last_result")
        if not last:
            print("No generation to save yet.")
            return None
        PLAYGROUND_DIR.mkdir(parents=True, exist_ok=True)
        filename = arg.strip() if arg.strip() else f"playground_{int(time.time())}.json"
        if not filename.endswith(".json"):
            filename += ".json"
        path = PLAYGROUND_DIR / filename
        append_to_json_file(path, last)
        print(f"Saved to {path}")

    else:
        print(f"Unknown command: {cmd}")
        print("Type /help for available commands.")

    return None


def read_multiline() -> str:
    """Read multiline input until closing triple quotes."""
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


def run_single_prompt(state: dict, user_text: str, raw_prompt: bool, output: str):
    """Run a single prompt and exit (non-interactive mode)."""
    # Build the final prompt
    if raw_prompt:
        prompt = user_text
    elif state["model_type"] == "instruct":
        prompt = build_chat_prompt(user_text)
    else:
        prompt = user_text

    # Print the full prompt before sending
    print_prompt(prompt, state["model_id"])

    start = time.time()
    result = state["generator"].generate.remote(
        prompt=prompt,
        max_tokens=state["max_tokens"],
        temperature=state["temperature"],
        top_p=state["top_p"],
    )
    elapsed = time.time() - start

    print_result(result, elapsed)

    # Save to file if --output was specified
    if output:
        PLAYGROUND_DIR.mkdir(parents=True, exist_ok=True)
        filename = output if output.endswith(".json") else output + ".json"
        path = PLAYGROUND_DIR / filename
        save_data = {
            "model_type": state["model_type"],
            "model_id": state["model_id"],
            "prompt": prompt,
            "user_input": user_text,
            "raw_text": result["raw_text"],
            "processed_text": truncate_to_complete_sentence(result["raw_text"]),
            "is_degenerate": detect_degenerate(result["raw_text"]),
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
        append_to_json_file(path, save_data)
        print(f"\nSaved to {path}")


@app.local_entrypoint()
def main(
    model: str = "base",
    temperature: float = -1.0,
    top_p: float = -1.0,
    max_tokens: int = -1,
    prompt: str = "",
    raw_prompt: bool = False,
    output: str = "",
):
    config = load_config()
    gen_params = config["generation"]

    # Use config defaults unless overridden by CLI
    if temperature < 0:
        temperature = gen_params["temperature"]
    if top_p < 0:
        top_p = gen_params["top_p"]
    if max_tokens < 0:
        max_tokens = 400

    model_type = model
    model_id = MODELS[model_type]

    state = {
        "model_type": model_type,
        "model_id": model_id,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "generator": LlamaPlayground(model_id=model_id),
        "last_result": None,
    }

    print("=" * 50)
    print("Llama 3.1 70B Playground (Modal)")
    print("=" * 50)
    print(f"Model:       {model_type} ({model_id})")
    print(f"GPU:         2x A100-80GB (160GB total)")
    print(f"temperature: {temperature}")
    print(f"top_p:       {top_p}")
    print(f"max_tokens:  {max_tokens}")
    if raw_prompt:
        print("Mode:        raw prompt (no chat template)")
    print("=" * 50)

    # Single-prompt mode: run once and exit
    if prompt:
        run_single_prompt(state, prompt, raw_prompt, output)
        return

    print("Type /help for commands. First prompt triggers model load (~60-120s).\n")

    while True:
        try:
            prompt_label = f"[{state['model_type']}]"
            line = input(f"{prompt_label} >>> ").strip()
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

        # Handle commands
        if line.startswith("/"):
            state["_force_raw"] = False
            state["_force_chat"] = False
            result_prompt = handle_command(line, state)
            if result_prompt is None:
                continue
            user_text = result_prompt
        else:
            state["_force_raw"] = False
            state["_force_chat"] = False
            user_text = line

        # Build the final prompt
        force_raw = state.get("_force_raw", False)
        force_chat = state.get("_force_chat", False)

        if force_chat:
            prompt = build_chat_prompt(user_text)
        elif force_raw:
            prompt = user_text
        elif state["model_type"] == "instruct":
            prompt = build_chat_prompt(user_text)
        else:
            prompt = user_text

        # Print the full prompt before sending
        print_prompt(prompt, state["model_id"])

        # Generate
        try:
            start = time.time()
            result = state["generator"].generate.remote(
                prompt=prompt,
                max_tokens=state["max_tokens"],
                temperature=state["temperature"],
                top_p=state["top_p"],
            )
            elapsed = time.time() - start

            print_result(result, elapsed)

            # Store for /save
            state["last_result"] = {
                "model_type": state["model_type"],
                "model_id": state["model_id"],
                "prompt": prompt,
                "user_input": user_text,
                "raw_text": result["raw_text"],
                "processed_text": truncate_to_complete_sentence(result["raw_text"]),
                "is_degenerate": detect_degenerate(result["raw_text"]),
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
