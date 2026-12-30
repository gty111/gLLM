# Native cache arena metadata

One Rust allocator (`ArenaCore` in `rust/engine_core/src/arena`), inside the
engine core, hands out ordinary and prefix-retained cache slots. It owns
physical occupancy, slot indexes, retention ages and allocation priority; next
to it the core keeps the prefix hash index, per-request incremental hash
chains, KV reference counts, snapshot slots and media slots. Python allocates
the GPU memory, builds the tensor views and resets or copies the slots a plan
names. It has no allocator.

What the two sides share is the slot grid (`arena::ArenaGrid`, in Python
`gllm._worker.ArenaGrid`): the physical page size, the pages a slot of each
cache spans, the page and recurrent-state slots that back padding rows, and how much one
request can use.

Before any prefix is retained, an ordered bitset selects free slots. The first
`mark_cached` call switches the same allocator to age-aware heaps. Uncached
slots remain the first allocation candidates, followed by older retained slots;
ties go to the lowest KV page, and to the highest slot of any other cache.
Releasing a request is synchronous: all ownership and candidate indexes are
updated before returning.

## Build

Install Rust (minimum 1.83) and use the normal Linux package installation:

```sh
pip install -e . --no-deps
```

The PEP 517 build environment installs `setuptools-rust`; Cargo compiles the
PyO3 extension in release mode. Source distributions include the Cargo sources
and lockfile. Wheels carry the Python 3.11+ stable ABI extension.

For an existing environment with build isolation disabled, install
`setuptools-rust>=1.10,<2` first. Rust and the compiled extension are required;
there is no Python allocator fallback.

On hosts that need a mirror, configure the toolchain before installing gLLM:

```sh
export RUSTUP_DIST_SERVER=https://rsproxy.cn
export RUSTUP_UPDATE_ROOT=https://rsproxy.cn/rustup
```

Add the following to `$CARGO_HOME/config.toml` (normally `~/.cargo/config.toml`):

```toml
[source.crates-io]
replace-with = "rsproxy"

[source.rsproxy]
registry = "sparse+https://rsproxy.cn/index/"
```

The mirror is a host setting and is not hardcoded into the package build.

## Checks

```sh
cargo test --manifest-path rust/Cargo.toml -p gllm-engine-core arena
pytest -q tests/test_cache_arena_granularity.py \
  tests/test_memory_manager_arena.py tests/test_cache_capacity.py
```

## Physical page granularity

`MemoryManager._cache_layouts()` collects persistent cache layouts before the
arena is allocated. The physical page size is the greatest common divisor of
those layouts' logical entry sizes, with a minimum of 1 KiB and scalar alignment.
When the GCD falls below that floor, each logical slot is rounded up to whole
physical pages; its tensor shapes and packed bank offsets are preserved.
New persistent cache groups must be included in this layout plan.

For a 1 MiB target KV entry, a 320 KiB draft KV entry and a 153944064-byte
recurrent state, the grain is 64 KiB. Target entries occupy 16 physical pages;
draft entries occupy five. Each group retains its own logical page IDs and
fixed tensor strides. The grain is computed once at initialization and remains
fixed for the lifetime of the arena, including later cache registrations.

Pipeline stages hold different layers, so their entries differ in size. They
exchange the sizes at startup and agree on one grid, where a cache spans the
same number of pages on every rank and each rank picks its own page size; a
slot id then names the same pages everywhere. All ranks also agree on the
number of target KV slots. This is startup-only CPU arithmetic; it adds no
device synchronization to request processing.

## Prefix cache metadata

The prefix index lives in the Rust engine core (`rust/engine_core`), next to
the allocator in its `arena` module (`arena::PrefixCore`): lookup and arena retain run in
one native operation, hit pages are pinned before any recurrent state or
snapshot is allocated, and a page enters the index only once a launched step
wrote its last slot. Python holds no prefix metadata. Hash keys follow the
multimodal content-derived ids in `Request.hash_token_ids`.

A hybrid model resumes a prefix only from a snapshot of its recurrent state,
which can be as large as the KV of thousands of tokens. Each snapshot refers to
the one before it in its chain. Once a chain has two newer ones, a snapshot is
redundant, unless two requests have already branched off there (a shared system
prompt, for example). While the arena has empty memory, redundant snapshots
stay usable. After that a new snapshot takes over the slot of a redundant one:
freed instead, the slot would fill with scattered KV pages, and the next
snapshot, which needs that many adjacent pages, would evict parts of other
chains.
