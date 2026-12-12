"""Staged MTP verify steps for tests that drive the runner without a worker."""
import numpy as np
import torch

from gllm.runtime.core_plan import DeviceStep, Plan, encode_rows
from gllm.runtime.input_data import pack_sampling
from gllm.runtime.input_kernels import ROW_W, RowField


def staged_verify_step(seqs, vocab_size, width, *, ctx=None, device="cuda"):
    """``(plan, DeviceStep)`` of a decode-only verify step over ``seqs``, as
    the worker hands it to the runner: ``width`` ids per row, the context
    before each row's uncached last token (``ctx``, default the records')
    and the rows' sampling parameters, and the records' recurrent-state
    blocks when they hold any. Page-table rows are 0."""
    n = len(seqs)
    meta = np.zeros((n, ROW_W), dtype=np.int64)
    meta[:, RowField.CTX] = [len(s.token_ids) - 1 for s in seqs] if ctx is None else ctx
    meta[:, RowField.QLEN] = width
    meta[:, RowField.PAGES] = 1
    blocks = [getattr(s, "ssm_block_table", None) for s in seqs]
    state = (np.asarray(blocks, dtype=np.int64)
             if blocks and all(b is not None for b in blocks) else None)
    plan = Plan(encode_rows(
        meta, np.zeros(n * width, dtype=np.int64), pack_sampling(seqs, vocab_size),
        num_decode=n, decode_width=width, state=state,
    ))
    return plan, DeviceStep(plan, torch.from_numpy(plan.words.copy()).to(device))
