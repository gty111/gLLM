import argparse

from gllm import LLM


def chat(llm: LLM):
    """Interactive REPL over the offline chat API."""
    print(
        "\nWelcome to the chatbot!\n"
        "Type '\\exit' to exit the chatbot.\n"
        "Type '\\clear' to clear the chatbot's history.\n"
    )
    history = []
    while True:
        prompt = input(">>> ")
        print()
        if prompt == "\\clear":
            history = []
            continue
        elif prompt == "\\exit":
            break
        history.append({"role": "user", "content": prompt})
        reply = llm.chat(history, progress_bar=False)[0]
        if reply.reasoning_content:
            print(f"[thinking]\n{reply.reasoning_content}\n[/thinking]\n")
        print(reply.text, "\n")
        history.append({"role": "assistant", "content": reply.text or ""})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chat with LLM")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--tp", type=int, default=1)
    args = parser.parse_args()

    chat(LLM(args.model, pp_size=args.pp, tp_size=args.tp))
