# Shared moderation prompt vs SCCD-specific prompt

Use the environment, data hashes and checkpoint in [SCCD.md](SCCD.md) and the
pinned control in [SCCD_BUDGET.md](SCCD_BUDGET.md). Run from repository root.
Both prompts use the same D3 rendering and A/B readout order, batch 32 and
ordered comments. Each produces one cached final-token vector per comment.

```bash
for pack in sccd_cn shared_moderation_cn; do
  python3 "$bench/sccd_budget.py" --pack "domain_packs/$pack.json" \
    --data "$data" --model-path "$model" --cache ../data/sccd_cache
done
OPENBLAS_NUM_THREADS=1 python3 "$bench/run_sccd_shared.py" --data "$data" \
  --model-path "$model" --cache ../data/sccd_cache --out "$out/sccd_shared.json"
```

The second command uses CPU only. Recompute the specific control and require
exact agreement with its committed operating points and selected training steps.
For an identity check add `--shared domain_packs/sccd_cn.json` and use a separate
output path. Matching inputs must give zero paired recall differences.

The shared prompt contains a generic content review question and two generic
options. SCCD labels and expression tags never enter the prompt. Each prompt
gets its own independently fitted linear probe for each adaptation budget,
with the same data, initialization, training and validation procedure. Zero
denotes untrained D3 readout with calibrated thresholds. Freeze all model
choices before fitting each cutoff on calibration. Report projected test PPV
and qualified recall under four priors. A missing qualified recall indicates
zero calls or failure to meet the precision floor. Inspect test.tp and test.fp
before interpreting weighted estimates. Never round thresholds before use.

Paired resampling uses 2000 common test-post bootstrap draws. The interval is
for raw recall (shared minus specific), irrespective of the P80 pass indicator.
The fraction passing P80 is conditional on these observed posts and the fixed
models and thresholds. It excludes training variability and unseen errors.
A prior experiment used the same test partition. This is a matched follow-up.

The secondary check at 5000 adaptation labels trains two extra binary heads
for explicit and implicit bullying, each against all remaining comments,
including other bullying. Subtype frequencies are natural within the fixed
binary task partitions. Stack all three heads for one matrix multiplication on
the shared vectors, recalibrate each independently, compare test calls with
separate head evaluation and record the maximum probability error. Subtypes
are related tasks, so this cannot establish transfer across independent risks.
