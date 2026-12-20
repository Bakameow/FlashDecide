# SCCD annotation budgets at P80

Follow [SCCD.md](SCCD.md) for input hashes, environment and checkpoint. From the
repository root with those variables set, run

```bash
python3 "$bench/run_sccd_budget.py" --data "$data" --model-path "$model" \
  --cache ../data/sccd_cache --batch 32 --out "$out/sccd_budget.json"
```

The script fills a private, resumable feature cache. Running sccd_budget.py
with the same arguments except --out optionally precomputes the seed features.
Keep a separate cache for different renderer, checkpoint content, precision or
runtime versions. Keys include the checkpoint directory name, schema, ordered
rows and batch size. Never commit embeddings or raw comments. A first-batch
readout parity check runs before any search. Intermediate JSON is updated
atomically. Wait for the final 'done' log before analyzing results.

## Matched design

The task is comment-only cyberbullying detection (CB positive). Seed 42,
frozen d3-mini backbone, no extra context. Exclude the previous pilot's
240/60/1500 comment IDs. Split by post hash bucket into train (0–4),
validation (5), calibration (6–7) and test (8–9). Check for overlap of
IDs, normalized texts and source posts across all four partitions.
The six nested budgets (100, 300, 600, 1000, 3000, 5000) each allocate
80% to training and 20% to model selection, both balanced. An additional
5000 calibration and 5000 evaluation labels are shared by all budgets.

* Evolution uses two rounds of error-driven edits from the SCCD clause bank.
  Screen candidates on up to 320 rows to bound GPU cost. Above the cap use
  160 positives, 128 ordinary negatives and 32 highest-scoring remaining
  negatives from the seed. Screen by grouped out-of-fold comparisons, with
  a 1% target prior and P80 objective. Apply the runner's validation gate.
  A rejected edit leaves the incumbent in place. All deployment priors
  share the same frozen schema at a given budget.
* The linear probe fits all training rows on seed final-token features.
  Initialize the 2560 weights from the A minus B readout and bias at zero.
  Optimize BCE using full-batch AdamW (lr 0.01, decay 0.05, 200 steps).
  Of steps 20, 50, 100 and 200, choose the earliest maximizing validation
  positive win rate against the highest-scoring 1% of negatives, rounded up
  (half credit for ties). This is a ranking proxy for low FPR.
* This compares two resource-constrained pipelines. Their model selection
  criteria and effective training sizes differ. Timing excludes seed feature
  extraction and final evaluation. Evolution times are incremental with
  cross-budget caching. Probe times include first-use optimizer setup.

## Interpreting results

Freeze models before fitting cutoffs. For each prior p in 0.001, 0.005, 0.01,
0.05, estimate PPV = p TPR / (p TPR + (1-p) FPR). This simulates label shift
with unchanged class-conditional distributions. On calibration, maximize
recall at projected PPV >= 0.8, breaking ties by precision. Use strict
score > cutoff and preserve ties. An infeasible calibration abstains at 1.
Apply the frozen cutoff once to test. Read test.projected_precision for
positive PPV and test.qualified_recall for R@P80. A null recall means there
were no calls or the PPV floor failed. test.precision is unweighted SCCD PPV.

Raw TP and FP are counts before prior reweighting. tp_posts and fp_posts
count distinct source posts. ppv_one_more_fp changes one true negative to a
false positive at fixed denominators and TP. This sensitivity diagnostic
is not a confidence bound. Zero observed errors cannot establish safety in
rare traffic. A single split with shared posts within each partition does
not establish a production operating point or a statistically optimal budget.

## Conditional uncertainty

After the run completes, replay the cached rows and verify TP/FP at each cutoff.

```bash
OPENBLAS_NUM_THREADS=1 python3 "$bench/sccd_budget_stability.py" \
  --data "$data" --model-path "$model" --cache ../data/sccd_cache \
  --report "$out/sccd_budget.json" --out "$out/sccd_budget_stability.json"
```

The replay uses the same training and validation data to reconstruct probe
weights and requires the selected step to match. Sample all 138 test posts
with replacement 2000 times, sharing the draws across methods, budgets and
priors. Report percentile intervals for raw recall and its paired difference
(probe minus evolution), plus the fraction of replicates meeting P80. Never
refit a threshold or select a different model on these draws. Intervals are
conditional on training and calibration. They exclude variation across seeds
and future domains. Resampling cannot generate an unseen false positive.
