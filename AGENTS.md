# AGENTS.md — FlashDecide Multi-Agent Architecture & PR Review Constitution

Every coding agent working on `FlashDecide` MUST read and obey these rules before editing any file or opening a PR. Automated checks (`python3 scripts/check_architecture_redlines.py`) and the Architect Reviewer enforce every clause below.

---

## 1. Strict File-Ownership Isolation (Zero Merge Conflicts)

To allow 6+ agents to work concurrently in parallel branches without git conflicts:

1. **Frozen Shared Contracts (DO NOT EDIT without an Architect RFC)**:
   - Root `pyproject.toml`, subpackage `pyproject.toml` files, `.github/workflows/ci.yml`
   - `packages/flashdecide-protocol/src/flashdecide_protocol/*`
   - `packages/flashdecide-evo/src/flashdecide_evo/config.py`
   - `packages/flashdecide-accel/src/flashdecide_accel/metadata.py`
   - `scripts/check_architecture_redlines.py`
   - `docs/D3_VLLM_BASELINE.md` (MUST READ for all `d3` prompt, `(1 + weight)` RMSNorm, `readout.safetensors`, hybrid `Qwen3.5` attention mode, and `uburst_209` GPU test path specs)
2. **Track Isolation**:
   - Only create or edit files inside **your assigned Track's `owned_paths` and `tests/track<N>_*/` directory** (see `docs/AGENT_TASKS.md`).
   - Do **not** modify top-level package `__init__.py` files or sibling tracks' directories. Import shared contracts directly from `flashdecide_protocol`, `flashdecide_evo.config`, or `flashdecide_accel.metadata`.

---

## 2. Five Hard Architectural & Mathematical Redlines (PR Gatekeepers)

1. **Zero Domain Hardcoding in `packages/`**:
   - Core libraries (`flashdecide-protocol`, `flashdecide-evo`, `flashdecide-accel`) MUST remain 100% domain-agnostic.
   - Never hardcode specific moderation category names (e.g., `"ad"`, `"organic"`, `"隐性广告"`, `"hatespeech"`), Chinese-only regexes, or binary-only (`len(C) == 2`) assumptions in `packages/`. Always operate on arbitrary `TypedOptionSchema` (`len(option_keys) >= 2` with generalized weights `option_weights[k] in [0, 1]`).
   - All task-specific texts and datasets belong exclusively in `domain_packs/` or `tests/`.
2. **Unidirectional Layering & Portability**:
   - `flashdecide-protocol` has zero heavy dependencies (stdlib only).
   - `flashdecide-evo` depends ONLY on `flashdecide-protocol` (and optional `numpy`); it MUST NEVER import `flashdecide_accel`, `vllm`, or `triton`.
   - Every custom GPU operator in `flashdecide-accel` MUST provide **both** a pure PyTorch Reference implementation (`forward_native` / `reference_*`, runnable on CPU for unit tests) **and** a Triton fused kernel (`triton_*`, guarded gracefully when Triton/CUDA is unavailable on CPU CI).
   - Never duplicate entire model files (e.g. copying `qwen2.py`) to hook into vLLM; use non-invasive layer/head wrapping via `DecisionModelAdapter`.
3. **Mathematical Invariance Boundaries**:
   - **Last-Layer Lossless Pruning (Track 6)**: Never drop `KV_proj` (`K^(L), V^(L)`) for preceding tokens `t <= r` that are causally visible to a readout token `r` or belong to a cacheable Prefix Cache block. Only prune `Q_proj`, Attention rows, `O_proj`, and `SwiGLU MLP` on Zone-1 non-readout context tokens, and prune full compute (including `KV_proj`) ONLY on Zone-3 trailing tokens `t > r_max`.
   - **Shared-State Tree Packing (Track 7)**: Branch `b` tokens MUST reset logical RoPE position IDs to `[trunk_len, trunk_len + branch_b_len)` (`TreeBranchLayout.logical_rope_positions()`) so predictions are strictly invariant to sibling branch order, length, or presence. Ephemeral branch KV blocks must never be registered into global Prefix Cache.
4. **Four-Split Data Hygiene & Orthogonal Ablation**:
   - `pool` (including `anchor` subset), `val` (stratified `M` folds), and `test` must have zero sample ID or normalized text overlap. Validation/test sets must NEVER be used for threshold selection, temperature recalibration, or violation-pair extraction.
   - Every algorithmic enhancement and kernel optimization must respect its `EvolutionConfig` / `DecisionRequestSpec` toggle and pass degeneration tests back to the baseline.
5. **Explicit Deterministic Seeding**:
   - Never call global `random.choice`, `random.sample`, `random.shuffle`, etc. Instantiate `random.Random(derived_seed)` explicitly from `EvolutionConfig.seed` and round index `t`.

---

## 3. Pre-PR Verification Commands

Before committing and opening a PR (`feat/track-<N>-<slug>` -> `main`), run both commands from repo root and ensure 0 errors:

```bash
python3 scripts/check_architecture_redlines.py
PYTHONPATH=packages/flashdecide-protocol/src:packages/flashdecide-evo/src:packages/flashdecide-accel/src \
  python3 -m unittest discover -s tests -p "test_*.py" -v
```
