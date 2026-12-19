"""The engine core's plan media rows match the reference computed from the
request records: rotary positions, placeholder masks, media slots and the
MTP head's shifted media, over chunked prefills, prefix hits and items
shared between prompts."""
import random

import numpy as np
import pytest
import torch

from gllm.multimodal import mrope
from gllm.multimodal.media import remote_media
from gllm.runtime.core_plan import Plan
from gllm.runtime.input_data import StagedRows
from gllm.runtime.sequence import GenerationSequence
from mm_reference import assert_media_rows_equal, media_rows

IMG, VID = 126, 127
PAGE = 4
PER_SLOT = 3


def _image(rng, images):
    """A known image (same content, same grid) or a new one."""
    if images and rng.random() < 0.6:
        return rng.choice(images)
    video = rng.random() < 0.3
    grid = [rng.randint(2, 3) if video else 1, rng.randint(1, 3), rng.randint(1, 4)]
    image = (len(images) + 1, video, grid)
    images.append(image)
    return image


def _requests(rng, n, tps):
    images, heads, seqs = [], [], []
    for sid in range(1, n + 1):
        tokens, spans, keys, grids = [], [], [], {"image": [], "video": []}
        if heads and rng.random() < 0.4:
            # Another prompt's head, its images included.
            head = rng.choice(heads)
            tokens, spans, keys = list(head[0]), list(head[1]), list(head[2])
            grids = {k: list(v) for k, v in head[3].items()}
        for _ in range(rng.randint(0, 3)):
            tokens += [rng.randint(3, 100) for _ in range(rng.randint(0, 6))]
            ident, video, grid = _image(rng, images)
            rows = grid[0] * grid[1] * grid[2]
            spans.append((len(tokens), len(tokens) + rows))
            keys.append(bytes([ident]) * 8)
            tokens += [VID if video else IMG] * rows
            grids["video" if video else "image"].append(grid)
            if rng.random() < 0.3:
                heads.append((list(tokens), list(spans), list(keys),
                              {k: list(v) for k, v in grids.items()}))
        tokens += [rng.randint(3, 100) for _ in range(rng.randint(1, 8))]
        seq = GenerationSequence(sid, tokens, [], output_len=rng.randint(1, 6))
        seq._core_req = None
        seq._media = None
        if spans:
            mask = torch.isin(torch.tensor(tokens), torch.tensor([IMG, VID]))
            seq._media = remote_media(mask, spans, keys)
            seq.mrope_table, seq.mrope_delta = mrope.segments(
                tokens, grids["image"], grids["video"], image_token_id=IMG,
                video_token_id=VID, spatial_merge_size=1, tokens_per_second=tps)
        seqs.append(seq)
    return seqs


class _Runner:
    """Runs the core's plans and checks each one's media rows."""

    def __init__(self, core, seqs, *, mrope, tps, mtp):
        self.core, self.mrope, self.tps, self.mtp = core, mrope, tps, mtp
        self.seqs = {s.seq_id: s for s in seqs}
        self.by_req = {}
        # Each item's slots, by content key, as the plans encode them.
        self.slots = {}
        self.pending = {}
        self.checked = self.with_media = self.waiting = 0
        # Prefill limits, as a disaggregated encoder's progress sets them.
        self.limits = {}

    def launch(self, data):
        plan = Plan(data)
        for r in plan["released"]:
            self.by_req.pop(r, None)
        for r, sid in plan["admitted"]:
            self.by_req[r] = self.seqs[sid]
            self.seqs[sid]._core_req = r
        for r, idx, slots in plan.mm_alloc():
            self.slots[self.by_req[r]._media.keys[idx]] = slots
        seqs = [self.by_req[r] for r in plan["req"]]
        n, nd = plan.num_rows, plan.num_decode
        meta = plan.meta
        ctx, qlen = meta[:, 0].copy(), meta[:, 1].copy()
        qsl = torch.tensor(np.concatenate(([0], np.cumsum(qlen))))
        ids = torch.zeros(int(qsl[-1]), dtype=torch.long)
        ids[int(qsl[nd]):] = torch.tensor(plan["tokens"], dtype=torch.long)
        # The core's view of the request's encoder progress.
        rows = StagedRows(ctx, qlen, ids, qsl, np.array(plan["samples"]),
                          np.array(plan["next"]), meta[:, 6].copy())
        reads = {}
        for seq in seqs[nd:]:
            if seq._media is not None:
                reads[seq._core_req] = [self.slots.get(k, []) for k in seq._media.keys]
        want, positions = media_rows(
            seqs, rows, nd, placeholders=[IMG, VID], mrope=self.mrope,
            tokens_per_second=self.tps, mtp=self.mtp, reads=reads, rows_per_slot=PER_SLOT,
            encodes=bool(plan.mm_alloc()), ready=self.limits)
        assert_media_rows_equal(plan.mm_rows(), want)
        assert plan.media_rows == sum(s._media is not None for s in seqs)
        lo, hi = plan.mrope_at
        got = plan.words[lo:hi].reshape(3, -1) if hi > lo else None
        if positions is None:
            assert got is None
        else:
            np.testing.assert_array_equal(got, positions.numpy())
        self.checked += n > nd
        self.with_media += want is not None and bool(want.visual.sum())
        self.waiting += want is not None and bool((want.mtp == -2).any())
        self.pending[plan["step"]] = [[7] if s else [] for s in plan["samples"]]

    def collect(self, step):
        return self.pending.pop(step)

    def speculate(self, seq_ids, reqs, ctx):
        return False

    def can_chain(self, seq_ids, top_ks):
        return False


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("mrope,mtp", [(True, True), (True, False), (False, False)])
def test_plan_media_rows_match_the_reference(seed, mrope, mtp):
    from gllm._engine_core import EngineCore

    rng = random.Random(seed)
    tps = rng.choice([1.0, 2.0, 0.5])
    seqs = _requests(rng, 24, tps)
    core = EngineCore(
        page_size=PAGE, num_pages=96, prefix_cache=True, maxd=6, maxp=24,
        max_num_batched_tokens=24, minp=1, iterp=1, init_new_token_ratio=0.7,
        min_new_token_ratio=0.1, schedule_method="chunked_prefill", table_rows=12,
    )
    core.register_mm(1, PER_SLOT)
    core.set_mm_rows([IMG, VID], mrope, tps, mtp)
    runner = _Runner(core, seqs, mrope=mrope, tps=tps, mtp=mtp)
    pending = list(seqs)
    for _ in range(400):
        for seq in pending[:rng.randint(0, 3)]:
            media = seq._media
            layout = {} if media is None else dict(
                media=media.core_items(), placeholders=media.core_placeholders(),
                segments=np.asarray(seq.mrope_table).ravel().tolist() if mrope else [])
            core.add_request(seq.seq_id, seq.token_ids, [2], seq.output_len, True,
                             mrope_delta=int(getattr(seq, "mrope_delta", 0)) if mrope else 0,
                             **layout)
            if media is not None and rng.random() < 0.6:
                # Only the first item's first rows have arrived.
                limit = media.spans[0][0] + 1
                core.set_prefill_limit(seq.seq_id, limit)
                runner.limits[seq.seq_id] = limit
            pending.remove(seq)
        core.tick(runner)
        for sid in list(runner.limits):
            if rng.random() < 0.1:
                core.set_prefill_limit(sid, None)
                del runner.limits[sid]
        if not pending and core.num_live_requests() == 0:
            break
    assert not pending and core.num_live_requests() == 0
    assert runner.checked and runner.with_media
    assert runner.waiting or not mtp


def test_layout_must_match_the_items():
    from gllm._engine_core import EngineCore

    core = EngineCore(
        page_size=PAGE, num_pages=16, prefix_cache=False, maxd=2, maxp=16,
        max_num_batched_tokens=16, minp=1, iterp=1, init_new_token_ratio=0.7,
        min_new_token_ratio=0.1, schedule_method="chunked_prefill", table_rows=4,
    )
    core.register_mm(1, PER_SLOT)
    media = [(5, 2, 1, 3)]
    with pytest.raises(Exception, match="media layout"):
        core.add_request(1, [1, IMG, IMG, 4], [2], 1, True, media=media,
                         placeholders=([1, 2], [0, 0], [0, 2]))
    with pytest.raises(Exception, match="media layout"):
        core.add_request(2, [1, IMG, IMG, 4], [2], 1, True, media=media,
                         placeholders=([2, 1], [0, 0], [0, 1]))
    core.add_request(3, [1, IMG, IMG, 4], [2], 1, True, media=media,
                     placeholders=([1, 2], [0, 0], [0, 1]))
