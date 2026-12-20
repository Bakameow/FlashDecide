# SCCD full fine-tuning with mmBERT-base

Use the SCCD CSV layout from SCCD.md. Keep all checkpoints outside git. The reference run used one NVIDIA A10, torch 2.13.0+cu129, Transformers 5.17.0 and SDPA. Run from the repository root with a CUDA environment supporting bfloat16 and fused AdamW. Install the Hugging Face CLI for the download.

```sh
set -eu
export PYTHONPATH=.:packages/flashdecide-protocol/src:packages/flashdecide-evo/src:packages/flashdecide-accel/src
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
rev=c5955035435e2bf121cde7f3c8863ef52ff35d82
mm=../data/mmBERT-base/$rev
hf download jhu-clsp/mmBERT-base --revision "$rev" --local-dir "$mm" --include '*.json' 'pytorch_model.bin' '*.model' '*.txt'
echo "8ea64ec1ea4eb8fca0fc14b69a2ae571de6bfbc25fd214bb932dd4aba6a3a04e  $mm/pytorch_model.bin" | sha256sum -c -
bench=benchmarks/evo_ablation
mkdir -p ../data/mmbert_reproduction
save=../data/mmbert_reproduction/models
report=../data/mmbert_reproduction/runs.json
python3 "$bench/sccd_mmbert.py" --data ../data/sccd --model-path "$mm" --save "$save" --out "$report"
python3 "$bench/verify_sccd_mmbert.py" --data ../data/sccd --save "$save" --report "$report"
```

Use a fresh report and save directory together for a new run. Existing reports skip completed seeds. Only resume with unchanged data, code, environment, base model and corresponding checkpoints. For the original run on uburst_209, use save=../data/sccd_mmbert_v1 and report=benchmarks/evo_ablation/results/sccd_mmbert.json. Each mode has one reloadable model, tokenizer and operating_points.json. No optimizer state is retained.

## Input and readout

- Use sccd_budget.partition and sccd_context.augment. The four disjoint partitions contain 4000 balanced training, 1000 balanced validation, 5000 calibration and 5000 test comments. All modes share the same post-disjoint split. Vary model and training order seeds 42 through 46.
- Encode raw strings separately without special tokens. Pack CLS, each available field and its trailing SEP. Use only the target for comment, prepend the first 180 characters of the original post for post, and insert up to 120 characters of a verified earlier parent between them for both. Skip unavailable parents. Use a 512-token cap with priority target, parent, post. Right pad using ID 0. No prompt, field names or user identifiers.
- The binary ModernBERT head takes the final layer mean over non-padding positions including boundaries. Fine-tune all parameters with cross entropy over three epochs, batch size 32, fused AdamW, learning rate 3e-5, weight decay 0.01, gradient norm cap 1 and linear decay after 10% warmup. Use FP32 parameters and BF16 autocast.
- Choose epoch per seed and saved seed per mode by validation pairwise win rate of positives against the five highest scoring negatives, giving ties half credit. Keep the earliest result on ties. The small negative tail makes selection noisy.
- Use sigmoid(logit_CB - logit_Non-CB) with CB at index 1. Select the highest recall at projected positive precision >= 0.8 on calibration, separately for each prior. Use strict score > threshold. A threshold of 1 abstains. Never tune on test. A null qualified recall signals no predictions or a failed precision floor. The projected precision assumes unchanged class conditional distributions. Zero observed false positives on 3680 negatives gives weak evidence at rare priors.
- Replay uses the same length bucketing, CUDA precision and batch sizes so that scores near the decision threshold remain comparable. Recalibrate after changing the inference stack. Compare to the frozen controls in SCCD_FIELDS.md as complete pipelines because prompts, encoders and training differ.
