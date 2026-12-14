import argparse
import json
import random
import time

from gllm import LLM

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark offline serving throughput")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--sharegpt-path", type=str, required=True)
    parser.add_argument("--num-prompt", type=int, default=8)
    parser.add_argument("--print-output", action="store_true")
    parser.add_argument("--gpu-memory-util", type=float, default=0.9)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--tp", type=int, default=1)
    args = parser.parse_args()

    llm = LLM(
        args.model,
        gpu_memory_util=args.gpu_memory_util,
        pp_size=args.pp,
        tp_size=args.tp,
    )
    with open(args.sharegpt_path) as f:
        completions = json.load(f)
    random.shuffle(completions)
    conversations, output_lens = [], []
    for completion in completions:
        if len(completion["conversations"]) < 2:
            continue
        if completion["conversations"][0]["from"] == "gpt":
            continue
        prompt = completion["conversations"][0]["value"]
        answer = completion["conversations"][1]["value"]
        input_len, output_len = len(llm.encode(prompt)), len(llm.encode(answer))
        if input_len > 1024 or input_len + output_len > 2048:
            continue
        conversations.append([{"role": "user", "content": prompt}])
        output_lens.append(output_len)
        if len(conversations) == args.num_prompt:
            break

    # Each request is capped at its reference answer's length.
    start = time.time()
    replies = llm.chat(conversations, max_tokens=output_lens)
    end = time.time()
    num_input_tokens = sum(r.prompt_tokens for r in replies)
    num_output_tokens = sum(r.completion_tokens for r in replies)
    if args.print_output:
        for r in replies:
            print("*" * 10)
            print(r.text)
    print()
    print(f"[Throughput(reqs/s)]: {round(len(replies)/(end-start),2)}")
    print(f"[Input tokens throughput(toks/s)]: {round(num_input_tokens/(end-start),2)}")
    print(f"[Output tokens throughput(toks/s)]: {round(num_output_tokens/(end-start),2)}")
