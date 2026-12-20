# Frozen D3 checkpoints on SCCD

Use the SCCD files and environment in SCCD.md and a CUDA GPU. Reference runs used an A10, Transformers 5.17.0 and PyTorch 2.13.0+cu129, without optional causal_conv1d or flash-linear-attention kernels. Download the pinned D3 repositories with their custom code. The final directory component must be the commit ID.

```bash
export PYTHONPATH=.:packages/flashdecide-protocol/src:packages/flashdecide-evo/src:packages/flashdecide-accel/src
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
lite=6c01fba14e74f63b70e1ef442b0b6d1b934339d5
nano=8198c9f763b046605b2f4827b4999971fa2c92c4
mini=bd0090dd758d32ba59ef5c749910a8e87fc4391f
for name in lite nano mini; do
  rev=${!name}
  dir=../data/d3-$name/$rev
  hf download vllm-sr/d3-$name --revision "$rev" --local-dir "$dir" --exclude 'assets/*'
  HF_HUB_OFFLINE=1 python3 benchmarks/evo_ablation/run_sccd_size.py \
    --data ../data/sccd --model-path "$dir" --cache ../data/sccd_cache \
    --save ../data/sccd_d3_size --out ../data/sccd_d3_size/sccd_size_$name.json
done
```

This benchmark reads the last token of the final normalized layer. The original post and target use the shared moderation schema. There is no second prompt pass at inference. Use the same post-disjoint split as SCCD_FIELDS.md. The backend uses BF16 with batch size 32 and no length sorting. Feature keys include the schema, revision, batch, sample IDs, inputs and labels. Mini may reuse the archived post-only feature cache at its exact revision. Live features for the first 512 rows must match the cache exactly. Compare the first native batch against the public backend and check both Mini readouts against the saved control across all five seeds and four priors.

The two-round search starts from the shared prompt. Map positive/negative clauses from the SCCD pack by option order. Follow run_sccd_budget.evolve at a 5000-label adaptation budget, screening on a 320-item subset with mined negatives and using a 1000-item validation set. Search uses seed 42 and 1% selection prevalence. Report a retained starting schema as unchanged. The linear and MLP heads train independently on the starting prompt only. Select each epoch and saved seed by validation rank. Every threshold is selected on calibration for positive PPV >= 80% under the specified prevalence. Do not count no predictions as success.

The save root contains one folder per backbone revision. For inference render the base schema in report.json and extract CPU float32 last-token states exactly as in run_paradigm_comparison._extract_hidden_states. Use run_sccd_size.score_head(Path(...), hidden) with linear.pt or mlp.pt. The bundle includes normalization, weights and four prior-specific thresholds. Predict positive only for scores strictly greater than the matched threshold. Both heads are reloaded and verified on calibration and test. The original and evolved schemas use the native readout.

Performance uses the same 512 training rows, the same order, one warm-up batch, then 16 individual batches of 32. Timing starts after prompt tokenization, includes padding, transfers, backbone and copying the last token to CPU. It omits classification heads, serving overhead and queueing. Report per-batch latencies and peak allocated CUDA tensors during this measurement including the model. This is a short hardware comparison, not a serving SLA.

## Nano calibration sensitivity

After observing the primary experiment, repeat the two head fits on cached Nano features. Verify all original choices and counts before comparing calibration floors of 80%, 85% and 90% with a fixed 80% test criterion. Use the report produced by the loop above.

```bash
python3 benchmarks/evo_ablation/sccd_size_floors.py \
  --report ../data/sccd_d3_size/sccd_size_nano.json --data ../data/sccd \
  --cache ../data/sccd_cache --out ../data/sccd_d3_size/sccd_size_nano_floors.json
```

This diagnostic requires the original cache and reuses the same test set. It produces a separate report and leaves all selected readouts and thresholds untouched. Revalidate any subsequent policy changes on fresh data.
