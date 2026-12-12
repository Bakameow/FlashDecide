# FlashDecide Multi-Agent Parallel Work Packages (`Track 1` – `Track 7`)

This document decomposes the full FlashDecide thesis specification (Feishu Wiki `方案设计`) into **7 file-disjoint, conflict-free work packages**.
**Mandatory Reference**: Read [`docs/D3_VLLM_BASELINE.md`](D3_VLLM_BASELINE.md) for the exact `vllm-sr/d3-mini` & `vllm-sr/d3-flash` (`Qwen3.5` hybrid backbone + `readout.safetensors` + `d3-code-readout-v1`) specification and `uburst_209` test asset paths so Algorithm optimization (`Tracks 1–4`) and vLLM `d3` inference optimization (`Tracks 5–7`) run **100% in parallel**!

- **Wave 1 (Immediate Parallel Dispatch — 6 Agents simultaneously)**: `Track 1`, `Track 2`, `Track 3`, `Track 5`, `Track 6`, `Track 7` have **zero mutual blocking dependencies** and **zero overlapping files**.
- **Wave 2 (End-to-End Integration & Ablation Suite)**: `Track 4` integrates `Tracks 1–3` into the WAL-backed `EvolutionRunner` and declarative `domain_packs/` (can also be started early against `flashdecide_protocol` ABC mocks).

---

## Track 1: Data Splits Hygiene, Dual-Readout Prompt Renderers & Graceful-Fallback Backends
- **Branch**: `feat/track-1-data-and-backends`
- **Owned Paths**:
  - `packages/flashdecide-evo/src/flashdecide_evo/data/` (`splits.py`, `pool.py`, `domain_loader.py`)
  - `packages/flashdecide-evo/src/flashdecide_evo/backends/` (`renderers.py`, `mock_backend.py`, `http_decision_backend.py`, `openai_reflection_backend.py`)
  - `tests/track1_data_backends/`
- **Core Deliverables**:
  1. `DatasetSplits`, `StratifiedPoolManager` & `JevBenchJsonlLoader`: Deterministic `SHA256(seed, round_idx)` pool construction (`1:1` or configurable balance tolerance), stratified `anchor` subset extraction (`D_anchor <= D_pool`), `M`-fold stratified `val` splitter, strict **zero-leakage assertion** (checks disjoint `sample_id` and normalized text SHA-256 across `pool`, `val`, `test`), and generic JSONL loader supporting JevBench-formatted task files (e.g. `/data1/uburst/ylm/jev/data/{chasm,cold,toxichn,hatexplain}`) without hardcoding task labels in code.
  2. `AnswerCodePromptRenderer` (including exact `d3-code-readout-v1` byte-level template mode per `docs/D3_VLLM_BASELINE.md` §2.1 alongside generic ChatML templates) & `OptionSpanPromptRenderer` implementing `PromptRenderer`: supports both `LayoutOrder.STATE_FIRST` and `LayoutOrder.SCHEMA_FIRST`, arbitrarily many `option_keys` (`>= 2`), deterministic key ordering, and exact `OptionSpanRange` calculation for `OPTION_SPAN`.
  3. `DecisionBackend` implementations:
     - `DeterministicMockDecisionBackend` (keyword/feature-hash logit simulator with temperature softmax for fast offline unit & integration tests);
     - `LocalD3TransformersBackend` (optional local GPU backend loading a `d3` or generic checkpoint via `AutoModel(..., trust_remote_code=True)` so `Tracks 1–4` can run real `d3-mini`/`d3-flash` algorithm evolution immediately on `uburst_209` before vLLM acceleration PRs finish!);
     - `HttpDecisionBackend` supporting **capability negotiation**: sends single `DecisionTreeRequest` when `capabilities().supports_tree_packing` is true (`/v1/decisions` / `/v1/systemone` accelerated endpoint), and automatically degrades to concurrent single-branch requests against vanilla servers, with in-memory `(schema_fingerprint, sample_id)` result caching.
  4. `OpenAICompatReflectionBackend` & `DeterministicMockReflectionBackend` implementing `ReflectionBackend` with structured JSON parsing for both `diagnose_and_revise` and `crossover`.
- **Acceptance Tests (`tests/track1_data_backends/test_*.py`)**:
  - Leakage detector raises `ValueError` on duplicate text across `pool` and `val`/`test`.
  - Same `(seed, round_idx)` produces identical batch order across runs.
  - Tree-packed vs degraded single-request execution paths yield identical `BatchEvaluationResult` within `1e-7`.

---

## Track 2: Noise-Resilient Violation Pair Extraction & Dual Trust-Region Revision Engine
- **Branch**: `feat/track-2-signals-and-reflection`
- **Owned Paths**:
  - `packages/flashdecide-evo/src/flashdecide_evo/signals/` (`stubbornness.py`, `clustering.py`, `violation_pairs.py`)
  - `packages/flashdecide-evo/src/flashdecide_evo/reflection/` (`edit_distance.py`, `constraints.py`, `engine.py`)
  - `tests/track2_signals_reflection/`
- **Core Deliverables**:
  1. `StubbornnessTracker`: maintains per-sample counter `u_s >= 0`; updates `u_s <- u_s + 1` when an active violation-pair sample fails to improve by `stubborn_min_margin` (`gamma_0 = 0.01`), or `max(0, u_s - 1)` when improved.
  2. `LightweightNGramEmbeddingProvider` (zero-external-model stdlib/numpy character/word n-gram hashed L2 embedding + seeded k-means clustering into `G` clusters) + pluggable `EmbeddingProvider` adapter.
  3. `ViolationPairExtractor`:
     - Raw threshold-free pairs `V = {(i, j) | y_i=-, y_j=+, q(+|x_i) > q(+|x_j)}` using `schema.aggregate_target_prob` (works for binary & multi-positive!).
     - Stubbornness-decayed score `tilde_Delta_ij = Delta_ij * (lambda ** (u_i + u_j))` (`lambda=1.0` -> patent baseline).
     - Round-robin Top-`K` selection across `G` semantic clusters (`G=1` -> pure global Top-`K`).
     - Exact Patent Eq. (5) shared-sample max-margin deduplication: retain pair `v=(i,j)` iff `v == argmax_{v' in G(i)} tilde_Delta_{v'}` OR `v == argmax_{v' in G(j)} tilde_Delta_{v'}`.
  4. `ConstraintChain` & `RevisionConstraint` implementations:
     - `SchemaStructureConstraint` (`requires_inference=False`): verifies immutable `option_keys`, non-empty texts, no label-leakage placeholders.
     - `AdaptiveEditDistanceConstraint` (`requires_inference=False`): character Levenshtein distance on `canonical_editable_text()` bounded by `max(L_abs, floor(rho * len(old_text)))` (`rho=0, L_abs=80` -> exact patent Eq. 6).
     - `AnchorKLTrustRegionConstraint` (`requires_inference=True`): mean predictive KL divergence `D_KL(q(.|x; m_old) || q(.|x; m_new)) <= max_anchor_kl` over `D_anchor` + high-confidence (`max_k q >= 0.9`) prediction flip-rate guard `<= max_anchor_flip_rate`, returning top-3 most-shifted anchor IDs in `ConstraintCheckResult`.
  5. `DiagnoseThenReviseCoordinator`: orchestrates pre-inference validation + diagnostic retry feedback (`max_constraint_retries`) and post-inference KL retry feedback.
- **Acceptance Tests (`tests/track2_signals_reflection/test_*.py`)**:
  - Under 15% synthetic flipped-label noise, stubbornness decay (`lambda=0.6`) demotes noisy pairs out of Top-`K` within 3 rounds, whereas `lambda=1.0` keeps selecting them.
  - Shared-sample merge matches exact Patent Eq. (5) behavior.
  - Single-character negation flip (`edit_distance=1`) passes edit constraint but is caught and rejected by `AnchorKLTrustRegionConstraint`.

---

## Track 3: Multi-Subset Pareto Archive, Prior-Shift Calibration & Online Gray-Zone Cascade
- **Branch**: `feat/track-3-pareto-and-calibration`
- **Owned Paths**:
  - `packages/flashdecide-evo/src/flashdecide_evo/pareto/` (`metrics.py`, `archive.py`)
  - `packages/flashdecide-evo/src/flashdecide_evo/calibration/` (`thresholds.py`, `temperature.py`, `cascade_router.py`)
  - `tests/track3_pareto_calibration/`
- **Core Deliverables**:
  1. `metrics.py`: exact tie-aware AUROC (matching Patent Eq. 4 `1 - (|V| + 0.5 * N_tie) / (N_+ * N_-)`), `F_beta`, Precision, Recall, FPR, and `M`-bin Expected Calibration Error (`ECE`) + weighted NLL.
  2. `ParetoArchiveManager`:
     - Maintains non-dominated candidates over `M`-fold score vectors `s(m) = (AUROC_1, ..., AUROC_M)`.
     - Dominance rejection, dominated eviction, capacity-cap (`pareto_max_size`) eviction of lowest mean score while **strictly protecting initial seed `m^(0)`**.
     - `select_complementary_parents()`: chooses `(m_a, m_b)` maximizing L1 complementarity `sum_r |s_r(m_a) - s_r(m_b)|` for crossover rounds; seeded uniform parent sampling for mutation rounds.
  3. Three `ThresholdCalibrationStrategy` implementations:
     - `ImportanceWeightedFBetaCalibrator`: weights pool positives/negatives by `w_+ = pi_prod / N_+`, `w_- = (1 - pi_prod) / N_-` (`pi_prod=0.5, beta=1.0` reproduces exact Patent Eq. 7!).
     - `BayesPriorOddsCalibrator`: analytical log-odds prior shift + cost ratio `c_FP / (c_FP + c_FN)`.
     - `NeymanPearsonFPRCalibrator`: selects minimum threshold satisfying empirical pool `FPR <= target_max_fpr`.
  4. `LightweightTemperatureCalibrator`: zero-inference-cost audit using cached `raw_logits`; fits 1D scalar `alpha_m in [0.5, 2.0]` via golden-section / Brent search minimizing prior-weighted NLL when `ECE > ece_recalibration_trigger`.
  5. `GrayZoneCascadeRouter`: calibrates asymmetric band `[tau_low, tau_high]` around `tau_star` such that prior-weighted gray-zone traffic fraction `<= system2_cascade_budget`, plus bounded reservoir sampler for hard-case feedback collection.
- **Acceptance Tests (`tests/track3_pareto_calibration/test_*.py`)**:
  - Tie-aware AUROC matches Patent Eq. (4) analytically.
  - `ImportanceWeightedFBetaCalibrator(target_prior=0.5, beta=1.0)` matches unweighted pool F1 argmax identically, and shifts `tau_star` upward monotonically when `target_prior` drops `0.5 -> 0.05 -> 0.005`.
  - Pareto archive never evicts `m^(0)` at capacity cap and rejects strictly dominated candidates.
  - `GrayZoneCascadeRouter` strictly respects `system2_cascade_budget` (`<= 1%`).

---

## Track 4: Idempotent Evolution Runner, WAL Checkpointing, Domain Packs & Ablation Suite
- **Branch**: `feat/track-4-runner-and-domains`
- **Schedule**: Wave 2 (integrates Tracks 1–3; may start early against `flashdecide_protocol` mocks).
- **Owned Paths**:
  - `packages/flashdecide-evo/src/flashdecide_evo/runner/` (`wal.py`, `engine.py`, `cli.py`)
  - `domain_packs/` (add 4 moderation task packs + 1 non-moderation intent/ticket routing pack)
  - `benchmarks/evo_ablation/`
  - `tests/track4_runner_domains/`
- **Core Deliverables**:
  1. `JsonlWalStore`: append-only JSONL write-ahead audit log persisting every round's sampled IDs, extracted violation pairs, System 2 diagnosis & revised schema, constraint metrics, chosen threshold, validation F1 / fold AUROCs, and accept/rollback status; supports **exact crash recovery jumping directly to Step 5** when Step 4 revision already exists on disk (Patent requirement).
  2. `EvolutionRunner`: complete end-to-end loop supporting both `EvolutionConfig.patent_baseline()` (single best-schema monotonic acceptance with `accept_tolerance_eps`) and `EvolutionConfig.full_thesis()` (Pareto archive + mutation/crossover + dual trust-region + prior-shift production bundle export).
  3. Declarative task packs in `domain_packs/`: covert ads (CN binary), toxicity (CN binary), offensive language (CN binary), hate/offensive speech (EN 3-class multi-positive), and customer-support escalation/intent routing (external generality validation pack).
  4. Configurable ablation runner in `benchmarks/evo_ablation/run_ablation_matrix.py` executing the 8-row Chapter 3 ablation table from config flags.
- **Acceptance Tests (`tests/track4_runner_domains/test_*.py`)**:
  - End-to-end 3-round patent embodiment simulation (Round 1 accepted, Round 2 over-length retry & no-op rollback, Round 3 accepted).
  - Simulated interruption after Step 4 resumes from WAL without re-calling System 2 and produces bit-identical final `DeploymentArtifact`.
  - Zero domain strings inside `packages/flashdecide-evo/`.

---

## Track 5: Optimization 1 — `FusedOptionReadout` & `OptionSpanReadout` (3-Tier Kernels + TP)
- **Branch**: `feat/track-5-fused-option-readout`
- **Owned Paths**:
  - `packages/flashdecide-accel/src/flashdecide_accel/ops/fused_readout/` (`reference.py`, `triton_kernel.py`, `span_readout.py`, `op.py`)
  - `benchmarks/micro_readout/`
  - `tests/track5_fused_readout/`
- **Core Deliverables**:
  1. `reference_fused_option_readout` & `reference_span_pool_readout` (pure PyTorch reference oracle working on CPU/CUDA in `fp32`/`bf16`/`fp16`): `RMSNorm (supporting norm_add_unit_offset: bool for Qwen3.5/d3 (1 + weight) as well as standard weight!) -> sparse row gather [N_readout, C_max] dot product (supporting both dedicated readout.safetensors [255, D] and full lm_head [248320, D]) -> temperature scaling -> masked fp32 safe-softmax`, returning `(probs, raw_logits)` with `-1` padding slots masked to `0.0` prob / `-inf` logit.
  2. `triton_fused_option_readout` & `triton_span_pool_readout`: single fused Triton kernel reading `hidden_states[r, :]` once from HBM, computing `fp32` RMSNorm in registers without intermediate HBM writeback, streaming only valid `option_token_ids[r, c]` rows from `vocab_weight`, scaling by `temperatures[r]`, and computing online `fp32` Safe-Softmax.
  3. Tensor Parallelism (`TP > 1`) reduction helper supporting both vocab-sharded (`[v_start, v_end)`) and hidden-sharded `ParallelLMHead` via compact `[N_readout, C_max]` `all_reduce` before temperature softmax.
  4. Unified `FusedOptionReadoutOp` dispatching `triton` -> `reference` fallback cleanly, plus micro-benchmark script reporting latency & HBM bytes saved vs `[Batch, 151936]` full-vocab `LMHead + Softmax`.
- **Acceptance Tests (`tests/track5_fused_readout/test_*.py`)**:
  - Numerical equivalence against full-vocab `[B, V]` RMSNorm + MatMul + index slice + temperature Softmax: `max |p_fused - p_full| < 1e-6` (`fp32`) and `< 1e-3` (`bf16`/`fp16`), across variable option counts `|C| in {2, 3, 8}` with `-1` padding.
  - Multi-shard `TP=2, 4` simulation matches single-rank reference within `1e-6`.
  - CPU test suite runs cleanly via PyTorch/stdlib reference even when CUDA/Triton is absent.

---

## Track 6: Optimization 2 — Prefix-Cache-Compatible 3-Zone Lossless Last-Layer Pruning & Generic Model Adapter
- **Branch**: `feat/track-6-last-layer-pruning`
- **Owned Paths**:
  - `packages/flashdecide-accel/src/flashdecide_accel/ops/last_layer_prune/` (`zones.py`, `sparse_query_attn.py`, `pruner.py`)
  - `packages/flashdecide-accel/src/flashdecide_accel/vllm_integration/adapter.py`
  - `benchmarks/micro_pruning/`
  - `tests/track6_last_layer_prune/`
- **Core Deliverables**:
  1. `classify_last_layer_zones(...)`: partitions flattened batch tokens into:
     - **Zone 1** (preceding causally visible context `t <= r` & cacheable prefix blocks): compute ONLY `input_layernorm + KV_proj + RoPE(K)` (+ KV cache write for full cacheable blocks); **100% skip `Q_proj`, Attention rows, `O_proj`, post-attn norm, and `SwiGLU MLP`**!
     - **Zone 2** (`readout_flat_indices`): full last-layer compute (`[N_readout, D]`).
     - **Zone 3** (trailing tokens `t > r_max` not needed by any readout or cache block): skip 100% of compute including `KV_proj`.
  2. `SparseQueryGatherAttention` (PyTorch Reference + Triton FlashDecoding-style sparse query kernel): computes GQA/MHA attention exclusively for `Q_readout [N_readout, H_q, d_h]` attending over each readout's visible `K, V` history.
  3. `DecisionModelAdapter` (`vllm_integration/adapter.py`): non-invasively wraps `model.layers[-1]` and readout head (`readout.safetensors` `[255, D]` on `d3` `Qwen3_5Model` with gated attention + `(1 + w)` head/layer RMSNorm, as well as standard `lm_head` on `Qwen2/Qwen3/Llama` CausalLMs; see `docs/D3_VLLM_BASELINE.md` §2.3) without copying model source files, collapsing `d3` Layer 31 attention from `O(L^2)` bidirectional to `O(L)` single-query attention (`1 x L`), and safely coexisting with **mixed batches**.
- **Acceptance Tests (`tests/track6_last_layer_prune/test_*.py`)**:
  - Exact mathematical equivalence test on two distinct mock/mini Transformer architectures (MHA & GQA, e.g. `H_q=8, H_kv=2`): pruned last layer output at `readout_flat_indices` matches unpruned full-sequence forward within `1e-6` (`fp32`) / `1e-3` (`bf16`).
  - Prefix-Cache invariance test: cached prefix KV blocks written during pruned forward match unpruned layer-`L` KV blocks bit-for-bit, and subsequent cache-hit requests yield identical probabilities.
  - Mixed-batch test: autoregressive token logits in a mixed batch remain untouched.

---

## Track 7: Optimization 3 — Shared-State Tree-Packed Multi-Readout, Batch-Invariant Determinism & Serving Plumbing
- **Branch**: `feat/track-7-tree-attention-and-determinism`
- **Owned Paths**:
  - `packages/flashdecide-accel/src/flashdecide_accel/ops/tree_attention/` (`packing.py`, `triton_tree_attn.py`, `determinism.py`)
  - `packages/flashdecide-accel/src/flashdecide_accel/vllm_integration/serving.py`
  - `benchmarks/e2e_serving/`
  - `tests/track7_tree_attention/`
- **Core Deliverables**:
  1. `pack_decision_tree_request(...)`: packs `SharedState (L_s)` + `M` branches `(L_1, ..., L_M)` into Ragged varlen / tree layout `[Trunk | Branch_1 | ... | Branch_M]`, constructs `TreeBranchLayout` with **reset logical RoPE positions `[L_s, L_s + L_b)` per branch**, supports configurable `shared_trunk_max_layer` (`num_layers` for `causal` mode forking both KV cache and Gated DeltaNet recurrent state at `L_s`; `first_full_attn_layer=3` for `d3` `"noncausal_full_attention"` mode per `docs/D3_VLLM_BASELINE.md` §2.3 for 100% lossless accuracy!), and marks branch KV slots as transient/ephemeral.
  2. `SharedTrunkBlockDiagonalAttention` (PyTorch Reference + Triton block-sparse kernel): skips inter-branch off-diagonal KV tiles entirely (zero compute on masked branch pairs), shares trunk KV tiles across branches, and supports GQA.
  3. `DeterminismMode` (`OFF`, `READOUT`, `FULL`): fixed KV tile size (`B_N = 64`) and fixed-order sequential `fp32` online-softmax statistics reduction `(m_i, l_i, acc_i)` independent of batch size `B`, eliminating Continuous Batching floating-point drift.
  4. `DecisionServingCoordinator` (`vllm_integration/serving.py`): end-to-end `/v1/decisions` & `/v1/systemone` request handler translating `DecisionTreeRequest` -> packed forward metadata -> `DecisionTreeResponse` (compatible with Tracks 5 & 6 via `DecisionForwardMetadata`).
- **Acceptance Tests (`tests/track7_tree_attention/test_*.py`)**:
  - **Single-Request Equivalence**: 1 packed tree request with `M=4` branches produces identical probabilities to 4 separate `[Trunk | Branch_b]` requests (`< 1e-6` in `fp32`).
  - **Branch-Permutation & Sibling-Isolation Invariance**: randomly permuting the `M` branches or inserting/removing an extra long sibling branch changes target branch probabilities by `0.0` (or `< 1e-6`).
  - **Batch-Size Invariance**: under `DeterminismMode.FULL` / `READOUT`, evaluating sample `x` alone (`B=1`) vs padded inside dynamic batches (`B=8, 32, 64`) satisfies strict drift bounds.
