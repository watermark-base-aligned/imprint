"""
Persistent vLLM inference server on Modal.

Deploys a Llama-3.1-70B model (base or instruct) on 2x A100-80GB GPUs.
The model loads once and stays in GPU memory. The container stays warm
for 10 minutes after the last request (configurable via scaledown_window).

Deployment:
    uv run modal deploy scripts/server.py

Development (stops on Ctrl+C):
    uv run modal serve scripts/server.py

Usage from client:
    uv run python scripts/client.py --model base --prompt "The quick brown fox"
    uv run python scripts/client.py --model instruct --batch --domain news_articles
"""

import modal

# ---------------------------------------------------------------------------
# Modal app & container image
# ---------------------------------------------------------------------------
VLLM_IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm>=0.6.0", "torch", "huggingface-hub", "torch-c-dlpack-ext")
)

app = modal.App("alignment-watermark-server")

# HuggingFace model IDs — full precision BF16
MODELS = {
    "base": "meta-llama/Llama-3.1-70B",
    "instruct": "meta-llama/Llama-3.1-70B-Instruct",
}

# System prompts for instruct model (per domain)
# SYSTEM_PROMPTS = {
#     "college_essays": (
#         "You are a college student writing an essay. "
#         "Write naturally and directly without any preamble or meta-commentary."
#     ),
#     "news_articles": (
#         "You are a journalist writing a news article. "
#         "Write the article directly without any preamble."
#     ),
#     "scientific_abstracts": (
#         "You are a researcher writing a scientific abstract. "
#         "Write the abstract directly without any preamble."
#     ),
#     "creative_fiction": (
#         "You are a creative writer. "
#         "Write the story directly without any preamble or meta-commentary."
#     ),
#     "code_python": (
#         "You are a Python programmer. "
#         "Write only the function implementation code, no explanations or markdown."
#     ),
# }


def build_chat_prompt(instruction: str, system_prompt: str | None = None) -> str:
    """Build a chat-formatted prompt for the instruct model using Llama 3.1 template."""
    if system_prompt:
        return (
            "<|begin_of_text|>"
            "<|start_header_id|>system<|end_header_id|>\n\n"
            f"{system_prompt}<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{instruction}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    return (
        # "<|begin_of_text|>"
        # "<|start_header_id|>user<|end_header_id|>\n\n"
        # f"{instruction}<|eot_id|>"
        # "<|start_header_id|>assistant<|end_header_id|>\n\n"
        f"{instruction}"
    )


# ---------------------------------------------------------------------------
# Modal remote class — runs on GPU
# ---------------------------------------------------------------------------
@app.cls(
    image=VLLM_IMAGE,
    gpu="A100-80GB:2",
    timeout=1800,
    scaledown_window=600,  # 10 min idle timeout
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
class LlamaServer:
    """Loads a vLLM model on Modal GPUs and serves generation requests."""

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

    def _make_sampling_params(self, max_tokens, temperature, top_p):
        from vllm import SamplingParams

        return SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=42,
        )

    def _extract_result(self, output) -> dict:
        return {
            "raw_text": output.outputs[0].text,
            "finish_reason": output.outputs[0].finish_reason,
            "prompt_tokens": len(output.prompt_token_ids),
            "completion_tokens": len(output.outputs[0].token_ids),
        }

    # -- Raw completion methods (for base model) ---------------------------

    @modal.method()
    def generate(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> dict:
        """Single raw text completion."""
        params = self._make_sampling_params(max_tokens, temperature, top_p)
        outputs = self.llm.generate([prompt], params)
        return self._extract_result(outputs[0])

    @modal.method()
    def generate_batch(
        self,
        prompts: list[str],
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> list[dict]:
        """Batch raw text completions."""
        params = self._make_sampling_params(max_tokens, temperature, top_p)
        outputs = self.llm.generate(prompts, params)
        return [self._extract_result(o) for o in outputs]

    # -- Chat completion methods (for instruct model) ----------------------

    @modal.method()
    def generate_chat(
        self,
        instruction: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        system_prompt: str | None = None,
    ) -> dict:
        """Single chat completion with Llama 3.1 chat template."""
        prompt = build_chat_prompt(instruction, system_prompt)
        params = self._make_sampling_params(max_tokens, temperature, top_p)
        outputs = self.llm.generate([prompt], params)
        return self._extract_result(outputs[0])

    @modal.method()
    def generate_chat_batch(
        self,
        instructions: list[str],
        max_tokens: int,
        temperature: float,
        top_p: float,
        system_prompt: str | None = None,
    ) -> list[dict]:
        """Batch chat completions with Llama 3.1 chat template."""
        prompts = [build_chat_prompt(inst, system_prompt) for inst in instructions]
        params = self._make_sampling_params(max_tokens, temperature, top_p)
        outputs = self.llm.generate(prompts, params)
        return [self._extract_result(o) for o in outputs]
