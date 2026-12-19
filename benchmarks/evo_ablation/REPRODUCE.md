# FlashDecide evaluation and bounded revision search

Run from the repository root. The commands below target the local A10 host.
They use the cached checkpoint and make no external reviewer calls.

```bash
source ../jev/.venv/bin/activate
export HF_HUB_OFFLINE=1
export PYTHONPATH=packages/flashdecide-protocol/src:packages/flashdecide-evo/src:packages/flashdecide-accel/src
model="$HOME/.cache/huggingface/hub/models--vllm-sr--d3-mini/snapshots/bd0090dd758d32ba59ef5c749910a8e87fc4391f"
bench=benchmarks/evo_ablation
out=$(mktemp -d)
python3 scripts/check_architecture_redlines.py
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

## Revision policies

The default runner preserves the existing whole-proposal search. Supply
`--search-width 4` to evaluate at most four distinct edits per reflection.
`--max-pool-fpr` optionally rejects candidates exceeding a predeclared
out-of-fold false-positive rate on the pool. The seed remains available even
if it exceeds this limit. A pool limit provides no production guarantee.

The search mines the entire pool, directs the next reflection according to
false positives and misses, and rechecks constraints on each editable subset.
A maximum of three stratified pool folds estimates the effect of a candidate
when its decision threshold is fitted on other pool folds. Ties use AUROC,
then text length. Only a pool winner goes to validation. The exported text
in search mode retains the best validation F score, even if exploratory
acceptance tolerates a decrease. The log stores scored edit fingerprints,
out-of-fold metrics and rejection state. Use a separate WAL for every split,
backend and configuration. A restart reuses the same WAL.

The following is an offline smoke test. The mock generator does not evaluate
the natural-language quality of new proposals.

```bash
python3 "$bench/run_thesis_eval.py" --pack domain_packs/offensive_language_cn.json \
  --data ../jev/data/cold/cold_test.jsonl --backend mock --reflection mock \
  --max-rounds 2 --search-width 4 --max-pool-fpr 0.2 --json-out "$out/smoke.json"
```

For a live run use the intended review provider's own credentials and an
approved dataset. The openai reflection backend sends text excerpts to that
endpoint. Set the key environment name, model and URL explicitly. The
five-row harness adds search to the existing comparisons. The runner CLI
runs only the specified policy and supports resumable WALs.

## Local evaluation with real d3-mini

```bash
python3 "$bench/run_edit_replay.py" --pack domain_packs/offensive_language_cn.json \
  --data ../jev/data/cold/cold_test.jsonl --model-path "$model" \
  --proposals domain_packs/proposals/offensive_language_cn.json \
  --json-out "$out/cold_edit_replay.json"

for pair in cold:offensive_language_cn toxichn:toxicity_cn hatexplain:hate_offensive_en; do
  dataset=${pair%:*}
  pack=${pair#*:}
  python3 "$bench/run_paradigm_comparison.py" --pack "domain_packs/$pack.json" \
    --data "../jev/data/$dataset/${dataset}_test.jsonl" --model-path "$model" \
    --prev-json "$bench/results/legacy/fd_${dataset}_t400.json" \
    --allow-legacy --skip-llm-direct --json-out "$out/${dataset}_platt.json"
done

python3 "$bench/run_official_calibration.py" --pack domain_packs/covert_ads_cn.json \
  --train ../jev/data/chasm/chasm_train.jsonl --test ../jev/data/chasm/chasm_test.jsonl \
  --model-path "$model" --json-out "$out/chasm_official.json"
python3 "$bench/run_official_calibration.py" --pack domain_packs/covert_ads_cn.json \
  --train ../jev/data/chasm/chasm_train.jsonl --test ../jev/data/chasm/chasm_test.jsonl \
  --model-path "$model" --length-bucketing --train-prior --json-out "$out/chasm_shift.json"

python3 benchmarks/micro_readout/bench_fused_readout.py --json-out "$out/readout.json"
python3 benchmarks/micro_pruning/bench_last_layer_prune.py --json-out "$out/pruning.json"
```

## Interpreting the files

- The two proposals for COLD are fixed text alternatives. The replay isolates
  screening policy from stochastic generation and does not test the live
  reviewer. It disables Pareto sampling, crossover and post-temperature
  fitting. The two arms share cached model scores. Never compare their
  wall times as independent runs.
- All three resampled tasks use seed 42 and 160/440/400 adaptation,
  validation and held-out samples. The 40 anchors belong to the pool.
  The 600-label probe trains on pool plus validation. The 160-label probe
  and text evolution have different access to validation feedback.
- The eight historical JSON files are unchanged exploratory logs. Their
  paradigm comparisons selected by test F1 and used bin centers for ECE.
  Current selection uses validation F1. New artifacts carry split hashes
  and task instructions. Legacy results lack both and require the explicit
  flag. A known mismatch always fails. The selection comparison replays
  text only, then fits calibration separately.
- Binary ECE now averages actual positive probabilities in ten equal-width
  bins. The midpoint approximation is stored separately. Only the benchmark
  metric changed. The existing runner temperature trigger remains unchanged.
- CHASM preserves all test rows including duplicate texts. A sensitivity
  analysis also keeps only the first row per normalized text. Both are
  scored against the same frozen schema. The extra prior correction uses
  all eligible training labels to estimate prevalence. This is a separate
  exploratory analysis. Compare formulas within the same run as bucketing
  can change BF16 predictions. No archived CHASM prompts are reused.
- Temperature-only replay caches raw logits. Optional length bucketing uses
  character count as a length proxy. No cross-request state is shared between
  different backends. Readout and pruning timings use synthetic inputs and a
  mock last layer. The maximum hidden-state deviation exceeds the 0.02 value
  in the pruning benchmark description. This is not an end-to-end speedup.

## Ablation support

```bash
python3 "$bench/run_ablation_matrix.py" --synthetic --max-rounds 3 \
  --search-width 4 --json-out "$out/matrix_smoke.json"
```

The eight default rows are retained. A nonzero search width adds a ninth
row. The matrix also accepts an explicit local checkpoint and external
reviewer, using the same backend and split throughout. Select them via
`--backend local --model-path ... --reflection openai --openai-base-url ...
--openai-model ... --api-key-env ...` together with the pack and data.
The matrix records validation results and per-policy reviewer cost. Validation
F1 here measures the fast decision model alone. The cascade band does not
simulate a reviewer response. Run fixed-budget replay separately.

## Local clause search and the original multiclass task

The ToxiCN pack includes a small hand-written set of additional clauses. In
each round the local proposer ranks unused clauses within each option by
the number of distinct violation examples from that class matching at least
one term. Pack order breaks ties. Terms are only used to rank clauses,
never to classify posts. The search can accept both additions, one, or
neither. A WAL records previously attempted additions for each parent.
The bank is a fixed prior and cannot invent a distinction outside the pack.

```bash
python3 "$bench/run_edit_replay.py" --pack domain_packs/toxicity_cn.json \
  --data ../jev/data/toxichn/toxichn_test.jsonl --clause-rounds 4 \
  --model-path "$model" --json-out "$out/toxichn_clauses.json"

python3 ../jev/scripts/hatexplain_to_jevbench.py --input ../jev/upstream/hatexplain \
  --output "$out/train" --splits train
python3 "$bench/run_multiclass.py" --pack domain_packs/hate_offensive_en.json \
  --test ../jev/data/hatexplain/hatexplain_test.jsonl --model-path "$model" \
  --json-out "$out/hatexplain_three_class.json"
python3 "$bench/run_multiclass.py" --pack domain_packs/hate_offensive_en.json \
  --train "$out/train/hatexplain_train.jsonl" --test ../jev/data/hatexplain/hatexplain_test.jsonl \
  --model-path "$model" --json-out "$out/hatexplain_offsets.json"
```

Use `--reflection clauses --search-width 4` on the runner CLI for a
resumable local policy. The CLI has its own splitting defaults. Use the
benchmark commands above for the archived 160/440/400 split. The clause
experiment disables crossover, archive and post-temperature recalibration.
Its validation and test labels are not available to the clause proposer.

For the original three-class task the first run uses the frozen schema and
all test rows. A second exploratory run fits only class intercepts, using
an independent 160-row sample of upstream training data after exclusion of
overlapping and duplicate text. The solver matches mean class probabilities
to smoothed pool frequencies. No external service, gradient updates or
test-dependent cutoffs are used. The test confusion matrix of the first run
motivated this follow-up. It is not an independent confirmation. Macro-F1
uses all three classes including those with no predicted positives.

## Nine-row GPU validation on a disjoint ToxiCN training subset

```bash
python3 "$bench/run_ablation_matrix.py" --pack domain_packs/toxicity_cn.json \
  --data ../jev/data/toxichn/toxichn_validation.jsonl --backend local \
  --model-path "$model" --reflection clauses --max-rounds 4 --sample-limit 300 \
  --search-width 4 --json-out "$out/toxichn_matrix.json"
```

This JevBench file was sourced from ToxiCN training data. The deterministic
300-row subset has no normalized text overlap with the 1,000 rows used in the
clause search experiment. All nine policies share 120 pool rows (32 anchors),
120 validation rows and 60 reserved rows. Only validation metrics are
reported. The archive can enable crossover if eligible parents are available.
The operator appends at most one additional clause per option from the second
parent. The per-policy usage field records actual crossover calls. The local
proposer has no external token cost or constraint retries. Some switches
change only deployment parameters, some may never fire and the last row
changes multiple parts of search together. Interpret the table accordingly.
