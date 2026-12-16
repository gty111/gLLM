"""GPU worker of the encoder service, started by the Rust ``gllm-encoder``
process (one per encoder replica, one GPU). It loads the vision tower and
serves the commands of its encoder; see :mod:`gllm.engine.encoder_worker`.
"""

import argparse
import os
import signal
import sys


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
    p.add_argument("--mm-processor-min-pixels", type=int, default=None)
    p.add_argument("--mm-processor-max-pixels", type=int, default=None)
    p.add_argument("--video-decode-device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--video-decode-threads", type=int, default=0)
    p.add_argument("--video-decode-segments", type=int, default=16)
    p.add_argument("--video-decode-workers", type=int, default=8)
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

    from gllm.engine.encoder_worker import EncoderWorker
    from gllm.multimodal.common import processor_config_hash
    from gllm.runtime.vision_encoder_runner import VisionEncoderRunner

    logger.info(f"Starting encoder worker {args.encoder_id} gpu={args.encoder_gpu}")
    runner = VisionEncoderRunner(
        model_path=args.model_path,
        load_format=args.load_format,
        mm_processor_min_pixels=args.mm_processor_min_pixels,
        mm_processor_max_pixels=args.mm_processor_max_pixels,
        mm_embed_cache_mb=args.mm_embed_cache_size,
        video_decode_device=args.video_decode_device,
        video_decode_threads=args.video_decode_threads,
        video_decode_segments=args.video_decode_segments,
        video_decode_workers=args.video_decode_workers,
    )
    runner.init()

    # The encoder's arena file is unlinked; it is opened through the
    # encoder's /proc/<pid>/fd entry.
    with open(args.media_arena, "r+b") as f:
        arena = mmap.mmap(f.fileno(), 0)

    worker = EncoderWorker(
        runner,
        args.encoder_id,
        command_addr=args.command_addr,
        event_addr=args.event_addr,
        media_arena=arena,
        processor_config_hash=processor_config_hash(args.model_path),
        max_vis_tokens=args.max_vis_tokens,
        nixl_backend=args.nixl_backend,
    )
    worker.setup()
    logger.info(f"Encoder worker {args.encoder_id} READY")

    def _sig(_signum, _frame):
        sys.stdout.flush()
        os._exit(0)

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    worker.serve_forever()


if __name__ == "__main__":
    main()
