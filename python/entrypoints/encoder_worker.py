"""GPU worker of the encoder service, started by the Rust ``gllm-encoder``
process (one per encoder replica, one GPU). It loads the vision tower and
serves the commands of its encoder; see :mod:`gllm.engine.encoder_worker`.
"""

import argparse
import signal


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="gLLM encoder GPU worker")
    p.add_argument("--model-path", required=True, type=str)
    p.add_argument("--load-format", choices=["auto", "dummy"], default="auto")
    p.add_argument("--encoder-gpu", type=int, default=0)
    p.add_argument("--encoder-id", type=str, required=True)
    p.add_argument("--command-addr", type=str, required=True)
    p.add_argument("--event-addr", type=str, required=True)
    p.add_argument("--media-arena", type=str, required=True)
    p.add_argument("--mm-embed-cache-size", type=float, default=256.0)
    p.add_argument("--video-segments", type=int, default=1)
    p.add_argument("--vision-attention-backend", choices=["auto", "fa4", "flashinfer", "fa3"],
                   default="auto")
    p.add_argument("--nixl-backend", choices=["UCX"], default="UCX")
    p.add_argument("--max-vis-tokens", type=int, default=16384)
    return p


def main():
    args = build_arg_parser().parse_args()

    # Select the physical GPU as the very first CUDA call: the gllm import
    # chain can create a context on device 0 before an in-process
    # CUDA_VISIBLE_DEVICES mask would take effect.
    import torch

    torch.cuda.set_device(args.encoder_gpu)

    from logger import logger

    from gllm.utils import init_logger

    init_logger()

    import mmap

    from gllm._worker import init_logging
    from gllm.engine.encoder_worker import EncoderWorker
    from gllm.multimodal.common import processor_config_hash
    from gllm.runtime.vision_encoder_runner import VisionEncoderRunner
    from gllm.transfer.nixl_transfer import NixlEndpoint

    init_logging("info")
    logger.info(f"Starting encoder worker {args.encoder_id} gpu={args.encoder_gpu}")
    runner = VisionEncoderRunner(
        model_path=args.model_path,
        load_format=args.load_format,
        attention_backend=args.vision_attention_backend,
    )
    runner.init()

    # The encoder's arena file is unlinked; it is opened through the
    # encoder's /proc/<pid>/fd entry.
    with open(args.media_arena, "r+b") as f:
        arena = mmap.mmap(f.fileno(), 0)

    worker = EncoderWorker(
        runner,
        NixlEndpoint(name=f"encoder-{args.encoder_id}", backends=(args.nixl_backend,)),
        arena,
        max_vis_tokens=args.max_vis_tokens,
        cache_mb=args.mm_embed_cache_size,
        video_segments=args.video_segments,
    )
    logger.info(f"Encoder worker {args.encoder_id} READY")
    # Serving stays in Rust, where Python would not get to handle a signal.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    worker.serve_forever(args.encoder_id, args.command_addr, args.event_addr,
                         processor_config_hash(args.model_path))


if __name__ == "__main__":
    main()
