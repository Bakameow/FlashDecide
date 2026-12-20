# SCCD body pooling and last-layer readout

Follow [SCCD_LAYERS.md](SCCD_LAYERS.md) for pinned inputs, Python paths and
the D3 feature caches. Only shared D3 features are needed. From the repo root
use the same batch size (32) and exact model revision.

```bash
args=(--data "$data" --model-path "$model" --cache ../data/sccd_cache --pack domain_packs/shared_moderation_cn.json)
python3 "$bench/sccd_textpool.py" "${args[@]}"
OPENBLAS_NUM_THREADS=1 python3 "$bench/run_sccd_textpool.py" "${args[@]}" --out "$out/sccd_textpool.json"
python3 "$bench/sccd_textpool_replay.py" "${args[@]}" --batches 4 --out "$out/sccd_textpool_replay.json"
```

The new body cache is private. Only aggregate statistics are exported.
To check the non-body controls without the new cache, add --full-only to
the second command and write to a separate path.

## Pooling

Locate the exact comment in the rendered state using the known data prefix.
Tokenize the whole chat once for offsets and verify the token IDs against the
ordinary backend. Keep tokens overlapping the half-open body span, including
tokens straddling a boundary. Report those counts. Left padding, instructions,
options and the comment prefix outside the span get zero pooling weight. The
attention context remains unchanged. We average contextualized residual
vectors at layers 16 and 24. The extraction pass exits after layer 24 since
the remaining features are cached. A bitwise comparison of the whole-prompt
layer-24 mean against the old cache is mandatory for every chunk.

## Comparison

Use the fixed post-disjoint 4000/1000/5000/5000 train, validation, calibration
and test splits from the preceding experiment. All candidates share a 64-unit
GELU MLP, per-vector normalization and training-only column standardization.
Repeat head seeds 42 through 46. Reproduce the full fusion and last32 controls
at every prior and seed, including raw TP and FP. Select the epoch by validation
rank as before. Fit thresholds only on calibration. The selected field ranks
pruning-compatible variants by validation score alone. Null qualified recall
means abstention or precision below the 80% floor. The paired bootstrap uses
2000 identical resamples of test posts for each pair, holding thresholds fixed.
The differences are raw recalls regardless of precision. Neither multiple
comparisons nor changes of traffic are covered by these intervals.

The primary contrast uses text24_last32 vs mean24_last32 with equal input
width and matched seeds. Only full_fusion requires all layer-32 output rows.
drop_mean32 removes that part. replace_mean32 and replace_text24 substitute
the full or body-only layer-24 mean while keeping the rest of full_fusion.

## Hardware diagnostic

The replay uses four consecutive batches from the beginning of the test
partition. It caches the real input and RoPE tensors to the final D3 block.
Dense replay uses the padded batch and normalizes the last outputs. The
existing sparse-query pruner packs valid rows, retains every real K/V, uses
the original positions and computes the last full-attention readout per row.
Precompute the zone plan and RoPE gather. Include hidden-state gather and
output normalization in the timed path. Warm up both paths and alternate
timing order over ten blocks of five calls using CUDA events. Report median
milliseconds per block invocation for each batch. These are isolated layer
measurements, excluding earlier layers, intermediate pooling, scheduling,
tokenization and classifier heads.

Check the dense readout against the previous cache. Retrain each compatible
seed-42 head and score the same prefix with dense and pruned final vectors.
Use dense calibration thresholds for both. Count flips and positive calls
per head and prior. Floating-point equivalence is empirical, and no full
sparse-path learning curve or end-to-end speedup is inferred.
