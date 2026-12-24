# Contributing to gLLM

Thanks for your interest in contributing to gLLM. This document covers how to
set up a development environment, make changes, and open a pull request.

## Quick start

```bash
# 1. Fork on GitHub, then clone your fork
git clone git@github.com:<your-user>/gLLM.git
cd gLLM

# 2. Create an environment and install in editable mode (Linux + CUDA required)
uv pip install -e .

# 3. Create a branch
git checkout -b feat/my-change

# 4. Smoke-check the install
python -c "import gllm; print('ok')"
```

gLLM currently targets **Linux** (including WSL). See [README.md](./README.md)
for supported models, launch modes, and serving examples.

## Source layout

Python library sources live directly in `python/`; Rust crates live in `rust/`,
whose `Cargo.toml` says what each crate is for.
The build maps `python/` to the installed `gllm` package and installs the
`gllm-frontend` server binary (`rust/frontend`) next to the Python interpreter;
building it needs Rust 1.95 or newer (`setup.py` refuses an older `cargo`)
and network access for its git dependencies. Front-end changes and vLLM crate
upgrades are checked with the scripts in `rust/frontend/parity/` (see its
README); CI runs clippy and the unit tests on the whole workspace. Install the checkout in editable mode before running
examples or tests; adding the repository root to `PYTHONPATH` does not install
the package.

## Development workflow

1. Prefer a focused change — one feature or fix per PR.
2. Match existing style around the code you touch (`python/`, `examples/`,
   `benchmarks/`).
3. If you change serving behavior, verify with a small model:
   ```bash
   gllm-frontend --model-path $MODEL_PATH --port $PORT
   python examples/client.py --port $PORT
   ```
4. Open a PR against `master` and link related issues (`Closes #123` /
   `Refs #123`). Roadmap tracking lives in
   [issue #20](https://github.com/gty111/gLLM/issues/20).

## Pull requests

- Describe **what** changed and **why**.
- Include a short **test plan** (commands or scenarios reviewers can reproduce).
- Update docs / examples when user-facing behavior or flags change.
- Bump the version in `setup.py` and `GLLM_VERSION` in
  `rust/frontend/src/http/mod.rs` only when intentionally cutting a release.
- Keep diffs small and avoid drive-by refactors unrelated to the PR.

## Reporting issues

When filing a bug, please include:

- gLLM version (`GET /version` or the package version)
- Model name / path and relevant launch flags (`--tp`, `--pp`, `--ep`, …)
- GPU / CUDA / PyTorch versions
- Minimal reproduction steps and error logs

Feature ideas and larger design discussions are also welcome via GitHub Issues.

## License

By contributing, you agree that your contributions will be licensed under the
[Apache License 2.0](./LICENSE).
