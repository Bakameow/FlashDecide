# SCCD shared representation ablation

Start from the data hashes, environment and variables in [SCCD.md](SCCD.md).
Reuse the shared prompt cache in [SCCD_SHARED.md](SCCD_SHARED.md) or precompute
it as shown below. This experiment fixes the 5000 adaptation label budget.
From the repository root set these variables and use local Hugging Face
snapshots with the revision as the last directory component. Only configs,
tokenizers and safetensors weights are required. The reference environment
used PyTorch 2.13.0 and Transformers 5.17.0, one A10 and four CPU threads.

```bash
bge=../data/bge-small-zh-v1.5/7999e1d3359715c523056ef9478215996d62a620
qwen=../data/Qwen3.5-4B/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
args=(--data "$data" --model-path "$model" --cache ../data/sccd_cache --pack domain_packs/shared_moderation_cn.json)
python3 "$bench/sccd_budget.py" "${args[@]}"
python3 "$bench/sccd_layers.py" "${args[@]}"
python3 "$bench/sccd_external.py" "${args[@]}" --external "$bge" --kind bge
python3 "$bench/sccd_lowrank.py" "${args[@]}" --external "$bge"
python3 "$bench/sccd_external.py" "${args[@]}" --external "$qwen" --kind qwen
OPENBLAS_NUM_THREADS=1 python3 "$bench/run_sccd_layers.py" "${args[@]}" \
  --out "$out/sccd_layers.json"
```

Keep caches private and separate for different software or encoder versions.
Precomputation resumes by chunk. The default head experiment uses all sources.
Use --sources bge to run the smaller comparison by itself. The cited snapshots
are BAAI/bge-small-zh-v1.5 and Qwen/Qwen3.5-4B. Qwen uses the text backbone
without image or generation heads. Both external encoders consume raw comments
up to 512 tokens. D3 uses the shared moderation prompt, so cross-encoder
differences include formatting and pooling effects.

## Design

Use the previous post-disjoint train/validation/calibration/test partitions
(4000/1000/5000/5000), with seed 42. Test data are reused from the prior
experiment for a paired comparison. Do not select a deployment variant using
the test rankings. The validation choice is the best positive win rate against
the top 1% of validation negatives, giving half credit to ties. Only five
negative examples form this tail, so selection can be noisy.

D3 last and mean denote the final token and the unpadded whole-prompt mean.
Layers 8/16/24 use residual outputs, 32 uses final RMSNorm. Verify bitwise
parity of the final token against the original cache on every chunk. Concat
joins last 16/24/32. Fusion joins last and mean at 16/32. Standardize each
source by per-row L2 normalization, then training-column centering and scaling
and clip to plus or minus eight. Fit independent linear or 64-unit GELU MLP
heads (dropout 0.2) with AdamW, lr 0.001, weight decay 0.05 and batch 256.
Choose among epochs 1, 2, 5, 10 and 20. Hard adds 0.25 times pairwise softplus
loss comparing all minibatch positives against the top 5% of negatives
(rounded down, at least one if available). Previous reproduces the original
shared probe including A/B initialization, unnormalized features and optimizer.
Compare new heads against one another to isolate the effect of layer choice.

The matched BGE runs use a raw CLS linear head trained with lr 0.002 and a
batch of 32. Both use training-mode encoder dropout. LoRA adds rank 8 updates
with scale 2 on all four layers' query and value projections, lr 0.0005.
Validate at each of four epochs. No original encoder weights are updated.
No D3/Qwen adapter training is included.

## Metrics

Transform new logits monotonically with sigmoid(logit/8) in float64 to limit
saturation. For each prior and precision floor calibrate a separate threshold
on the calibration partition only. A null qualified recall means abstention
or failed test precision. P80 includes a 2000-draw paired test-post bootstrap
against the previous probe, reporting unconditioned recall differences and
fraction passing the gate. It cannot estimate the prevalence of unseen errors.
Implicit TP counts are diagnostic only. Average precision integrates the
step precision-recall curve with ties grouped, both on the observed SCCD mix
and reweighted under class-prior shift. At each FPR cap maximize calibration
recall and break ties by fewer false positives. Record test FPR and recall
even if the cap fails. Neither the reporting grid nor the resampling selects
a threshold on the test set.

## Head initialization sensitivity

Run the following optional diagnostic to reproduce the second results file.

```bash
OPENBLAS_NUM_THREADS=1 python3 "$bench/run_sccd_layers.py" "${args[@]}" \
  --sources d3 --out "$out/sccd_d3_only.json" \
  --seed-sweep "$out/sccd_layer_seeds.json"
```

Repeat the 22 new D3 heads at seeds 42 through 46. Keep all data partitions
and representations fixed. Vary initialization, training order and MLP dropout,
reselect epochs and recalibrate per fit. The original control is deterministic
and excluded. This follow-up is exploratory and does not estimate robustness
to new traffic. Never select the best seed using test performance.
