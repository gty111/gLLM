<p align="center">
    <img src=docs/pic/gLLM.svg height=600>
</p>

<h4 align="center">
An Efficient and Versatile Inference Engine for Distributed LLM Serving
</h4>


---

## What is gLLM?

gLLM is an efficient and versatile inference engine for distributed LLM serving. It supports a wide range of models (**dense**, **MoE**, **multimodal/vision-language**, and **hybrid-attention** architectures from HuggingFace) and deployment scenarios (**offline/online inference and interactive chat**). Under the hood, gLLM integrates features like **continuous batching**, **paged attention**, **chunked prefill**, **prefix caching**, **cuda graph**, **token throttling**, **pipeline parallelism**, **expert parallelism** and **tensor parallelism**, delivering **equivalent or superior** inference speed compared to mainstream inference engines while keeping a **minimal** code base. You can also see gLLM as an LLM inference playground for experiments or academic research.

## Used by

<p align="left">
  <a href="https://yatcc-ai.com/en/">
    <img src="docs/pic/yatcc.webp" alt="YatCC logo" width="60" height="60">
  </a><br>
  <a href="https://yatcc-ai.com/en/"><strong>YatCC</strong></a>
</p>

*Latest News* :fire:
- [2026/12/08]: gLLM supports Qwen4 for text and multimodal inference, including FP8 checkpoints and MTP speculative decoding. See [Qwen4 support](docs/qwen4_exp_support.md#qwen4-moe) :tada:
- [2026/09/18]: gLLM is used by [YatCC](https://yatcc-ai.com/en/) to power its LLM inference services :rocket:
- [2026/08/31]: DeepSeek V4 is supported — native mHC hyper-connections, learned C4/C128 KV compression, lightning indexer, and MXFP4 experts, with fused Triton kernels throughout the decode path :tada:
- [2026/08/25]: Qwen3.8 is supported :tada:
- [2026/07/19]: DeepSeek V3.2 is supported — with DeepSeek Sparse Attention (DSA) in both prefill and decode, and an FP8 sparse indexer :tada:
- [2026/06/15]: Kimi K2.5, K2.6 and K2.7-Code are supported — including vision (image + video) input :tada:
- [2026/06/05]: [Encoder disaggregation](docs/encoder_disaggregation_usage.md) is supported, decoupling the multimodal encoder from the LLM for better resource utilization :rocket:
- [2026/05/27]: Qwen3.5/3.6 is supported — dense, MoE, VL, and FP8 :tada:


<details>
<summary>Previous News</summary>

- [2025/12/04]: Cuda graph is supported :tada:
- [2025/11/19]: DeepSeek V3/R1 is supported :laughing:
- [2025/09/19]: [DynaPipe](https://openreview.net/forum?id=D6w7wIN360) is accepted by NeurIPS'25. Congratulations :smiling_face_with_three_hearts:
- [2025/08/15]: Qwen2.5 VL is supported :hugs:
- [2025/08/01]: DeepSeek V2 is supported :clap:
- [2025/07/12]: FP8 quantization for Qwen3/2.5 is supported :tada:
- [2025/06/27]: [gLLM](https://doi.org/10.1145/3712285.3759823) is accepted by SC'25. Congratulations :smiling_face_with_three_hearts:
- [2025/06/21]: Expert parallelism is integrated :heart_eyes:
- [2025/06/14]: Tensor parallelism is now integrated, allowing joint deploying with pipeline parallelism :sunglasses:
- [2025/05/05]: MoE architecture is supported. Try Qwen2/3 MoE models :star_struck:
- [2025/04/29]: Qwen3 day 1 support. Come and try Qwen3 :tada:
- [2025/04/27]: gLLM is open sourced :earth_asia:
- [2025/04/27]: We support multi-node deployments. You can serve your model across different machines :blush:
- [2025/04/21]: We release our paper on [arXiv:2504.14775](https://arxiv.org/abs/2504.14775) :partying_face:
- [2025/03/15]: Chunked prefill has been integrated. You can input any length of text you want :hugs:
- [2025/03/01]: Pipeline parallelism has been integrated. You can run any size of model you want :laughing:
- [2025/02/27]: We apply numerous optimizations which lowers CPU overhead a lot :clap:

</details>

## Key Features

- **Broad model support**: dense, MoE, multimodal/vision-language, and hybrid-attention architectures from HuggingFace, including FP8 checkpoints.
- **Flexible parallelism**: pipeline, tensor, and expert parallelism that can be freely combined for single- or multi-node deployments.
- **High-performance execution**: continuous batching, paged attention, chunked prefill, prefix caching, and cuda graph.
- **Balanced scheduling**: token throttling for smoother pipeline utilization across prefill and decode (see below).
- **Versatile serving**: offline batch inference, online serving, and interactive chat.

## Installation

Install from source with one GPU backend on Linux. The Rust frontend and
engine core are built for both backends. Install the Rust toolchain, a C
compiler, and the Python and OpenSSL development headers for your system.

**NVIDIA (CUDA 13.0)**

```bash
uv pip install --torch-backend cu130 \
  --extra-index-url https://docs.sglang.ai/whl/cu130/ -e '.[cuda]'
```

**AMD (ROCm)**

Install the ROCm 10.2 wheels from AMD's index. Set `GPU_ARCH` to your
GPU's architecture target to select the matching device wheels.
[AMD GPU compatibility matrix](https://rocm.docs.amd.com/en/docs-10.2.0/compatibility/compatibility-matrix.html)

```bash
: "${GPU_ARCH:?Set GPU_ARCH to the ROCm architecture target for your GPU}"
uv pip install --index https://stable.repo.amd.com/rocm/whl-next/ \
  "rocm[device-${GPU_ARCH}]==10.2.0" \
  "torch[device-${GPU_ARCH}]==2.14.0+rocm10.2.0" \
  "torchvision[device-${GPU_ARCH}]==0.29.0+rocm10.2.0" -e '.[rocm]'
```

If the host also has a system ROCm installation, use the SDK from the
Python environment for runtime library discovery:

```bash
export ROCM_HOME="$(python -c 'from pathlib import Path; import _rocm_sdk_core; print(Path(_rocm_sdk_core.__file__).resolve().parent)')"
export ROCM_PATH="$ROCM_HOME"
export LD_LIBRARY_PATH="$ROCM_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The ROCm reference path supports eager, single-GPU inference for unquantized dense text models.
For a Qwen3 checkpoint, pass `--attention-backend sdpa`,
`--disable-cuda-graph`, and `--no-sleep-mode` after the frontend's `--`
separator. Both backends reserve virtual space for the KV arena and commit
its final size after profiling. `--gpu-memory-util` optionally caps that
budget. GPU support for HIP virtual memory management is required on ROCm.

## Quickstart


### Launch OpenAI-Compatible Server (Intra-node)

The server implements current OpenAI-compatible `/v1/chat/completions`,
`/v1/completions`, `/v1/models`, and the core text, image/file-input, and
function-tool subset of `/v1/responses`. Responses image inputs accept URLs and
data URLs. File inputs accept URLs or Base64 data for images, text/code, and CSV
files; PDF inputs and `file_id` references are not yet supported.
Both APIs support [structured JSON output](docs/structured_output.md), including
token-level JSON Schema constraints and streaming.
Unsupported hosted features return an OpenAI-style
`unsupported_parameter` error instead of being silently ignored.

The server is the `gllm-frontend` binary (Rust, built and installed by
`pip install`). It starts the engine workers and talks to them directly;
engine arguments go after `--`:

```bash
# Front-end flags: 'gllm-frontend -h'; engine flags: 'python -m gllm.entrypoints.worker -h'
gllm-frontend --model-path $MODEL_PATH --port 8000 -- --tp 2
```

Media are given as data URLs or http(s) URLs (request bodies up to
`--max-request-mb`, default 1024). JPEG decoding matches PIL when
`libturbojpeg.so.0` is on the loader path (`apt install libturbojpeg0` or
`conda install libjpeg-turbo`), and video inputs need an `ffmpeg` executable on
`PATH`; the server warns at startup when a multimodal model is missing either.

### Offline Inference

`gllm.LLM` runs the same Rust front end in-process (tokenizer, chat template,
media preprocessing, sampling defaults), so offline and online requests behave
the same. Engine arguments are the ones after `--` above, with underscores:

```python
from gllm import LLM

llm = LLM(MODEL_PATH, tp_size=2)
# Raw prompts or token ids, no chat template (POST /inference/v1/generate).
outputs = llm.generate(prompts=["The capital of France is"], output_lens=[16])
print(outputs[0].text, outputs[0].token_ids)
# Chat messages, images included (POST /v1/chat/completions).
replies = llm.chat([{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
    {"type": "text", "text": "What is in this image?"}]}], max_tokens=64)
print(replies[0].text)
```

```bash
python examples/chat.py --model $MODEL_PATH
python examples/batch_inference.py --model $MODEL \
    --sharegpt-path $SHARE_GPT_PATH --num-prompt $NUM_PROMPT \
    --gpu-memory-util $GPU_MEMORY_UTIL
```

### Launch OpenAI-Compatible Server (Multi-node)

`--tp/--pp/--dp` give the global sizes; with `--nnodes N` every node runs an
even, contiguous share of the ranks. Node 0 runs the front end, the other nodes
run only workers:

```bash
# Node 0
gllm-frontend --model-path $MODEL_PATH --port $PORT -- \
    --pp $PP --nnodes 2 --node-rank 0 --master-addr $NODE0_ADDR --master-port $MASTER_PORT
# Node 1
gllm-frontend --model-path $MODEL_PATH -- \
    --pp $PP --nnodes 2 --node-rank 1 --master-addr $NODE0_ADDR --master-port $MASTER_PORT
```

> **Notes:**
> - Every node passes the same engine arguments except `--node-rank`
> - The nodes reach each other at the address of the interface that routes to
>   `--master-addr`; pass `--node-addr` to choose another one
> - Set environment variables `NCCL_SOCKET_IFNAME` and `NCCL_IB_DISABLE` properly

### Client Completions
```bash
# Launch server first
python examples/client.py --port $PORT
```

### Interactive Online Chat
```bash
# Launch server first
python examples/chat_client.py --port $PORT
```

### Evaluate Output Quality
```bash
# Launch server first
python benchmarks/evaluate_mmlu_pro.py --model $MODEL
```

## Supported Models

- Kimi Series: K2.7-Code, K2.6, K2.5, K2-Instruct, K2-Base, Moonlight
- DeepSeek Series: DeepSeek V4, DeepSeek V3.2, DeepSeek R1, DeepSeek V3, DeepSeek V2
- Qwen Series: [Qwen4](docs/qwen4_exp_support.md#qwen4-moe), Qwen3.8, Qwen3.6, Qwen3.5, Qwen3 VL, Qwen3, Qwen2.5 VL, Qwen2.5, Qwen2
- Llama Series: Llama3.2, Llama3.1, Llama3, Llama2 and deepseek-coder
- Mixtral Series: Mixtral-8x7B, Mixtral-8x22B
- ChatGLM Series: Glm4 and Chatglm3

## Supported Quantization Methods

- fp8 (E4M3 W8A8; block-wise or per-tensor weight scales, dynamic/static activation; linear + MoE; requires device capability >= 8.9)
- Qwen4 block-wise FP8 MoE on SM80 via Marlin W8A16 at TP=EP=1. See the [runtime requirements](docs/qwen4_exp_support.md#qwen4-moe).
- int4 (compressed-tensors pack-quantized, routed-expert MoE)
- mxfp4 (E2M1 weights with E8M0 group scales, routed-expert MoE; used by DeepSeek V4)

## Roadmap

- [ ] Support more models
- [ ] Support more quantization methods


## Cite Our Work

```
@inproceedings{10.1145/3712285.3759823,
author = {Guo, Tianyu and Zhang, Xianwei and Du, Jiangsu and Chen, Zhiguang and Xiao, Nong and Lu, Yutong},
title = {gLLM: Global Balanced Pipeline Parallelism Systems for Distributed LLMs Serving with Token Throttling},
year = {2025},
isbn = {9798400714665},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3712285.3759823},
doi = {10.1145/3712285.3759823},
booktitle = {Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis},
pages = {1725–1741},
numpages = {17},
keywords = {LLM, Inference, Parallelism, Pipeline Bubbles, Throttling, Runtime},
location = {},
series = {SC '25}
}
```

```
@misc{guo2025rserveoverlappingencodingprefill,
title={RServe: Overlapping Encoding and Prefill for Efficient LMM Inference},
author={Tianyu Guo and Tianming Xu and Xianjie Chen and Junru Chen and Nong Xiao and Xianwei Zhang},
year={2025},
eprint={2509.24381},
archivePrefix={arXiv},
primaryClass={cs.DC},
url={https://arxiv.org/abs/2509.24381}
}
```

```
@inproceedings{
xu2025dynapipe,
title={DynaPipe: Dynamic Layer Redistribution for Efficient Serving of {LLM}s with Pipeline Parallelism},
author={HongXin Xu and Tianyu Guo and Xianwei Zhang},
booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
year={2025},
url={https://openreview.net/forum?id=D6w7wIN360}
}
```

## Acknowledgment

We studied the architecture and reused code from these existing projects: [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang) and [TD-Pipe]().
