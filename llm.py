import requests
import time
from dataclasses import dataclass

@dataclass
class LLMResponse:
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency: float
    finish_reason: str

def send_message(messages: list[dict[str, str]]) -> LLMResponse:
    """
    Sends a prompt to the model and returns its generated response.
    """

    endpoint = "http://127.0.0.1:8080/v1/chat/completions"

    payload = {
        "model": "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 1024,
        "stream": False,
        "stop": ["<|im_end|>"]
    }

    start = time.perf_counter()
    response = requests.post(endpoint, json=payload, timeout=(5, 120))
    end = time.perf_counter()
    latency = end - start
    
    response.raise_for_status()

    data = response.json()
    choice = data["choices"][0]
    usage = data["usage"]

    return LLMResponse(
        content=choice["message"]["content"].removesuffix("<|im_end|>"),
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        total_tokens=usage["total_tokens"],
        latency=latency,
        finish_reason=choice["finish_reason"]
    )

    
