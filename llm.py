import requests


def send_message(prompt: str) -> str:
    """
    Sends a prompt to the model and returns its generated response.
    """

    endpoint = "http://localhost:8080/v1/chat/completions"

    payload = {
        "model": "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.2,
        "max_tokens": 500,
        "stream": False,
        "stop": ["<|im_end|>"]
    }

    response = requests.post(endpoint, json=payload, timeout=120)

    response.raise_for_status()

    data = response.json()

    return data["choices"][0]["message"]["content"]