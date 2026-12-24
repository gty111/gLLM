# ROCm deployment

## Installation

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

## Serving

ROCm supports unquantized dense text models on one node, with tensor
(`--tp`), pipeline (`--pp`), and data (`--dp`) parallelism. The product of the
three sizes is the GPU count. Both GPU platforms reserve virtual space for
the KV arena and commit its final size after profiling. `--gpu-memory-util`
optionally caps that budget. ROCm requires GPU support for HIP virtual memory
management.

## Attention and graphs

On ROCm, the default `auto` setting tries AITER first and falls back to
SDPA if the startup probe fails. AITER supports FP16 and BF16 caches with a
page size divisible by 16. Select `--attention-backend aiter` to require it,
or `--attention-backend sdpa` to select SDPA directly. To install the optional
Triton-only AITER build, which skips building AITER’s C++/HIP and CK operators:

```bash
export AITER_TRITON_ONLY=1
uv pip install 'git+https://github.com/ROCm/aiter.git@v0.1.32'
```

Keep `AITER_TRITON_ONLY=1` set when launching with that build. AITER supports
full decode graph replay on ROCm. SDPA executes decode without a full graph.
On supported single-stage models, `--piecewise-cuda-graph on` can capture
prefill and mixed-forward segments while leaving ROCm attention eager.
`--disable-cuda-graph` forces eager execution on either GPU platform.

## Sleep and wake

On ROCm, `POST /sleep?level=1` backs up weights to host RAM and releases the
weights and KV mappings via HIP virtual memory management. The worker and its
runtime allocations stay resident. `POST /sleep?level=2` stops local workers
while keeping the HTTP frontend running. An inference request or
`POST /wake_up` wakes either level.

See [Sleep mode](sleep_mode.md) for the full endpoint and idle-timeout options.
