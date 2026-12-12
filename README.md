# FlashDecide

**FlashDecide** is a dual-system zero-parameter structured decision evolution and vLLM inference acceleration framework:

- **Fast Adaptation (System 2 -> System 1 Offline Evolution)**: Threshold-free ranking violation pair extraction (with historical stubbornness noise decay & semantic cluster coverage), diagnose-then-revise updates under dual trust-region constraints (adaptive edit distance + anchor predictive KL divergence), multi-subset AUROC Pareto archive with complementary crossover, and prior-shift threshold mapping (`50%` balanced pool -> `<1%` sparse online prior) with gray-zone dual-system cascade routing.
- **Fast Inference (Non-Invasive vLLM Structured Decision Acceleration)**: Three-tier portable custom operators (`PyTorch Reference` -> `Triton` -> optional `CUDA`) featuring `FusedOptionReadout` (`AnswerCode` & `OptionSpan` + TP reduction), Prefix-Cache-compatible 3-zone lossless last-layer token pruning, and `SharedTrunkBlockDiagonalAttention` tree-packed multi-readout with batch-invariant deterministic reduction.

---

## Repository Layout

```text
FlashDecide/
├── AGENTS.md                        # Mandatory architecture redlines & file-ownership rules
├── docs/AGENT_TASKS.md              # 7 disjoint parallel agent work packages (Tracks 1-7)
├── scripts/
│   └── check_architecture_redlines.py # Automated CI gatekeeper (domain-agnosticism & layering)
├── packages/
│   ├── flashdecide-protocol/        # Frozen domain-agnostic schemas, wire types & ABC contracts
│   ├── flashdecide-evo/             # Offline evolution, prior calibration & cascade router
│   └── flashdecide-accel/           # Non-invasive vLLM acceleration metadata, adapters & kernels
├── domain_packs/                    # Declarative task configs (moderation & general routing)
├── benchmarks/                      # Micro-benchmarks (Roofline/HBM) & orthogonal ablation suites
└── tests/                           # Contract tests + isolated per-track unit test directories
```

## Quick Verification

```bash
python3 scripts/check_architecture_redlines.py

PYTHONPATH=packages/flashdecide-protocol/src:packages/flashdecide-evo/src:packages/flashdecide-accel/src \
  python3 -m unittest discover -s tests -p "test_*.py" -v
```
