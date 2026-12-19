"""Sequential token-level Qwen4 prefix benchmark against one ready gLLM worker."""

import csv
import random
import sys
from time import perf_counter_ns

from gllm.distributed.comm import IPCPackage, zmqComm
from gllm.entrypoints.worker import ipc_paths
from gllm.runtime.sequence import GenerationSequence


def measure(comm, key, tokens):
    seq = GenerationSequence(key, tokens, [], 8, ignore_eos=True, temperature=0.0, top_k=1)
    seq.requested_output_len = 8
    seq.model_max_length = 8192
    output = []
    start = perf_counter_ns()
    comm.send_ipc_package(IPCPackage([seq]))
    while True:
        if not comm.output_socket.poll(60000):
            raise TimeoutError(key)
        reply = comm.recv_output()
        now = perf_counter_ns()
        if reply.request_errors:
            raise RuntimeError(reply.request_errors)
        for request, token in zip(reply.act_schedule_ids, reply.next_tokens):
            assert request == key
            if not output:
                first = now
                hit = reply.prompt_cache[key][0]
            output.append(token)
            last = now
        if key in reply.free_ids:
            assert len(output) == 8
            return hit, round((first - start) / 1e6, 3), round((last - first) / 7e6, 3), output


def documents(comm, tokenizer_path, writer):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(tokenizer_path)
    tasks = [
        "Describe its operation in detail.",
        "Explain the schedule and give examples.",
        "When does calibration take place?",
        "Who is responsible for calibration?",
        "How frequently is it calibrated?",
    ]
    for trial in range(9):
        doc = f"Record {chr(65 + trial)}: " + "The sensor is calibrated every Monday. " * 255
        prompts = [tokenizer.encode(doc + task).ids for task in tasks]
        shared = next(i for i, group in enumerate(zip(*prompts)) if len(set(group)) > 1)
        for step, tokens in enumerate(prompts + prompts[-1:]):
            result = measure(comm, 1000 + trial * 6 + step, tokens)
            writer.writerow([trial, len(tokens), shared, step, *result])
            sys.stdout.flush()


def main(prefix, tokenizer_path=None):
    comm = zmqComm(None, None, None, *ipc_paths(prefix), frontend=True)
    comm.init()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["trial", "length", "shared", "step", "cached", "ttft_ms", "tpot_ms", "tokens"])
    if tokenizer_path:
        return documents(comm, tokenizer_path, writer)
    key = 0
    for trial in range(9):  # trial 0 warms all shapes
        for length, shared in [(1800, 1776), (1786, 1776), (1807, 1792), (3848, 3824)]:
            rng = random.Random(trial * 10000 + length)
            common = [1000 + trial * 4000 + length] + rng.choices(range(100, 30000), k=shared - 1)
            for step in range(6):
                if step < 5:
                    tokens = common + [200 + step] + rng.choices(range(100, 30000), k=length - shared - 1)
                key += 1
                writer.writerow([trial, length, shared, step, *measure(comm, key, tokens)])
                sys.stdout.flush()


if __name__ == "__main__":
    main(*sys.argv[1:])
