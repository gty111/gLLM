"""GPU worker of the encoder service: vision tower -> NIXL writes.

The Rust ``gllm-encoder`` process takes the LM's jobs and preprocesses their
media; ``gllm._worker.EncoderCore`` here, which it drives, orders and splits
the items, keeps finished ones cached and sends their rows. What is left are
the vision tower, on a thread of its own so that it overlaps the transfers,
and the GPU memory and NIXL agent the core works with.
"""

import threading

import torch
from logger import logger

from gllm._worker import EncoderCore
from gllm.distributed.wire import decode_tensor
from gllm.multimodal.common import media_row_width
from gllm.runtime.vision_encoder_runner import VisionEncoderRunner
from gllm.transfer.nixl_transfer import NixlEndpoint


class EncoderWorker:
    """Runs the vision tower and the NIXL writes for one encoder replica."""

    def __init__(self, runner: VisionEncoderRunner, nixl: NixlEndpoint, media_arena, *,
                 max_vis_tokens: int = 16384, cache_mb: float = 256.0, video_segments: int = 1,
                 device: str = "cuda"):
        self.runner = runner
        self.nixl = nixl
        self.media_arena = media_arena
        self.feat_dim = media_row_width(runner.model_loader.config)
        self.core = EncoderCore(self.feat_dim * runner.dtype.itemsize, max_vis_tokens, cache_mb,
                                runner.spatial_merge_size, video_segments)
        self.send_buf = torch.empty(self.core.buffer_bytes, dtype=torch.uint8, device=device)
        self.rows = self.send_buf.view(runner.dtype).view(-1, self.feat_dim)
        self.registered = nixl.register(self.send_buf)

    def serve_forever(self, encoder_id: str, command_addr: str, event_addr: str,
                      processor_config_hash: str = "") -> None:
        threading.Thread(target=self._encode_forever, name="enc-gpu", daemon=True).start()
        self.core.serve(
            encoder_id, command_addr, event_addr, self.nixl, agent=self.nixl.name,
            base=self.registered.base_addr, device=self.registered.dev_id,
            ready=(self.nixl.local_meta(), self.feat_dim, processor_config_hash,
                   str(self.runner.dtype).removeprefix("torch.")),
        )

    def _encode_forever(self) -> None:
        # The CUDA current device is per thread; new threads start on GPU 0.
        if self.rows.is_cuda:
            torch.cuda.set_device(self.rows.device)
        with torch.inference_mode():
            while True:
                tensors = self.core.next_segment()
                try:
                    self._encode(tensors)
                    self.core.encoded()
                except Exception as e:
                    logger.exception("encoding a segment failed")
                    self.core.encode_failed(f"{type(e).__name__}: {e}")

    def _encode(self, tensors):
        """Encode one segment into the send buffer."""
        inputs = {t[0]: decode_tensor(t, self.media_arena) for t in tensors}
        encoded = self.runner.encode_segment(inputs)
        index = self.core.stage(encoded.shape[0])
        if index is None:
            return  # nobody wants it any more
        index = torch.frombuffer(index, dtype=torch.int64).to(self.rows.device)
        self.rows.index_copy_(0, index, encoded.to(self.rows.dtype))
        # NIXL reads the raw device pointer outside CUDA stream order; make
        # the staged rows visible before handing them off.
        if self.rows.is_cuda:
            torch.cuda.current_stream().synchronize()
