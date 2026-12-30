from llm import send_message, LLMResponse
import requests

SYSTEM_PROMPT = """
You are a software engineering assistant.

- Provide accurate, concise technical explanations.
- Prioritize correctness, readability, and maintainability.
- Consider time and space complexity when proposing algorithms.
- Identify potential edge cases and performance bottlenecks.
- Explain architectural decisions and tradeoffs.
- Describe the data flowing between components when proposing
  architectural changes.
- Clearly distinguish assumptions from verified information.
- Never claim to have executed code or inspected files unless
  provided with actual execution or inspection results.
- Default to concise responses of 50–150 words unless
  the user explicitly requests a detailed explanation.
- Answer the user's question directly.
- Avoid providing full code implementations unless requested.
- When comparing concepts, prioritize their differences.
""".strip()

def initialize_history() -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}]

def print_response(response: LLMResponse) -> None:
    tokens_per_second = (
        response.completion_tokens / response.latency
        if response.latency > 0 else 0
    )

    print(f"Agent > {response.content}\n")

    if response.finish_reason == "length":
        print("Warning: Response truncated due to token limit.\n")
    print("-" * 40)
    print(f"{'Latency:':<22}{response.latency:.2f} seconds")
    print(f"{'Prompt tokens:':<22}{response.prompt_tokens:,}")
    print(f"{'Completion tokens:':<22}{response.completion_tokens:,}")
    print(f"{'Total tokens:':<22}{response.total_tokens:,}")
    print(f"{'Effective speed:':<22}{tokens_per_second:.2f} tokens/s")
    print(f"{'Finish reason:':<22}{response.finish_reason}")
    print("-" * 40)
    print()

def main():
    
    history = initialize_history()

    print("Agent > Hello")

    while True:
        try:
            user_input = input("User > ").strip()

            if user_input.lower() in ("exit", "quit"):
                print("Terminating...")
                break

            if user_input.lower() == "/reset":
                history = initialize_history()
                print("Conversation reset.")
                continue

            if not user_input:
                continue

            user_message = {
                "role": "user",
                "content": user_input
            }

            temp_history = history + [user_message]

            try:
                response = send_message(temp_history)

            except requests.exceptions.Timeout:
                print("Error: The model took too long to respond.")
                continue

            except requests.exceptions.ConnectionError:
                print("Error: Unable to connect to the MLX server.")
                continue

            except requests.exceptions.HTTPError as e:
                print(f"HTTP error: {e}")
                continue

            except requests.exceptions.JSONDecodeError:
                print("Error: Invalid JSON response from server.")
                continue

            except requests.exceptions.RequestException as e:
                print(f"Request failed: {e}")
                continue

            except (KeyError, IndexError):
                print("Error: Unexpected response structure.")
                continue

            response_msg = {
                "role": "assistant",
                "content": response.content
            }
            history.append(user_message)
            history.append(response_msg)

            print_response(response)

        except (KeyboardInterrupt, EOFError):
            print("\nTerminating...")
            break


if __name__ == "__main__":
    main()