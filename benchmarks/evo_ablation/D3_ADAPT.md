# D3 low-supervision and transfer experiments

Run from the repository root with the local Python environment from SCCD_SIZE.md. All experiment code and saved tensors are offline. Raw inputs are excluded from Git. Use one local model snapshot per revision as shown below. Model code executes through the existing D3 backend. Only run trusted snapshots. The experiment uses the same 32-row unsorted BF16 layout as the frozen controls.

The SCCD CSV hashes and download commands are in SCCD.md. COLD and ToxiCN use the validation and test JSONL exports in the JevBench layout. Each file has an id, state.text, expected, and a labels array ordered with the risk label first. The script normalizes NFKC, case and whitespace and drops duplicate targets and overlaps with SCCD before selecting splits. It assigns duplicate texts to the first available domain and prioritizes test rows within a domain. Training-only transformations, gradient updates and teacher fitting exclude the validation, calibration and test labels. Validation selects checkpoints and was used in the earlier prompt search. Calibration is independent and uses positive-class precision. The project has reused these test sets in earlier explorations. Do not claim independent deployment validation.

## Run

```bash
set -eu
export PYTHONPATH=.:packages/flashdecide-protocol/src:packages/flashdecide-evo/src:packages/flashdecide-accel/src
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
bench=benchmarks/evo_ablation
dst=../data/d3_adapt
mkdir -p "$dst"
edge=../data/d3-edge/bee5e872f75b9c5d1405767bf244a6948b95c0af
lite=../data/d3-lite/6c01fba14e74f63b70e1ef442b0b6d1b934339d5
nano=../data/d3-nano/8198c9f763b046605b2f4827b4999971fa2c92c4
mini="$HOME/.cache/huggingface/hub/models--vllm-sr--d3-mini/snapshots/bd0090dd758d32ba59ef5c749910a8e87fc4391f"
for name in mini nano lite edge; do
  args=(--data ../data/sccd --cache ../data/sccd_cache --external ../jev/data --model-path "${!name}")
  python3 "$bench/d3_capture.py" "${args[@]}" --domains sccd cold toxichn
  python3 "$bench/d3_lora.py" "${args[@]}" --save "$dst" --out "$dst/${name}_lora.json"
  python3 "$bench/verify_d3_adapters.py" "${args[@]}" --save "$dst" --report "$dst/${name}_lora.json"
  python3 "$bench/d3_readouts.py" "${args[@]}" --domains sccd cold toxichn --save "$dst" --out "$dst/${name}_features.json"
  for study in transfer repeat thread cluster; do
    more=()
    if [ "$study" != repeat ]; then more=(--save "$dst"); fi
    python3 "$bench/d3_$study.py" "${args[@]}" "${more[@]}" --out "$dst/${name}_$study.json"
  done
done
python3 "$bench/d3_prompt_pair.py" --data ../data/sccd --cache ../data/sccd_cache --model-path "$nano" --out "$dst/nano_pe.json"
python3 "$bench/d3_cascade.py" --data ../data/sccd --cache ../data/sccd_cache --model-path "$mini" --save "$dst" --out "$dst/cascade.json"
python3 "$bench/d3_route_replay.py" --data ../data/sccd --cache ../data/sccd_cache --model-path "$nano" --mini "$mini" --save "$dst" --out "$dst/route_live.json"
```

Use the Mini post-only context cache from SCCD_CONTEXT.md under the shared schema. It is required for Mini parity and the prompt-pair teacher. For the Nano two-prompt comparison, first run the original SCCD_SIZE.md Nano baseline with its selected prompt to populate both view caches. The decision capture itself can populate initial non-Mini caches. The benchmark verifies the original Lite, Nano and Mini post controls where available. If there is no archived input, compare the first batch in each partition against the public model. Keep the report, selected head directory and cache together for resumes. Restart in a new directory when changing code, seed, prompt, weights, splits or hyperparameters. Capture uses one final normalized token per row plus six auxiliary states and two frozen residuals. The cache is for offline ablations and is much larger than a deployed readout.

## Experiment families

* **d3_readouts** uses the protocol in SCCD_FIELDS.md. The post field is truncated at 180 characters. Other domains only have current text. Fit each column transform and selection index on the corresponding training subset. Compare the final token, a mid-layer token, a late token, a late nonpadding mean, final attention output-projection input, residual, and FFN down-projection input. The concatenated bank excludes the residual. Filter 256 dimensions by fixed random index, absolute mean difference (called fisher in code), minimum signed difference over four leave-group-out fits, or that minimum divided by a smoothed hard-negative spread. The diverse variant expands the tail shortlist to 2048 and repeatedly divides each remaining score by one plus the sum of squared correlations with dimensions selected so far. Fit both linear and MLP heads on the fixed random subset. The MLP has 64 hidden units. Use 80, 400 and 4000 training labels and validation counts of 20, 100 and 1000 when available. These budgets exclude calibration. Seeds 42–46 vary training order and initialization.
* **d3_lora** compares matched 10-epoch controls and adapter updates with seeds 42–44. Train only the last-position corrections to the final down projection and optionally the attention output projection. The centered variant subtracts the training mean and scales the input by a fixed RMS, which introduces a constant offset. The low-rank path uses FP32 residual arithmetic and the frozen FFN uses BF16. When both projections are updated, the replay uses the cached final residual plus the paired difference FFN(updated)-FFN(frozen) computed with the same mini-batch layout. It logs the uncorrected drift on the first 32 training examples and checks the corrected output against the frozen head to 1e-5 before fitting. The native readout ablation divides the difference by the checkpoint temperature. All logits are divided by 8 before the evaluation sigmoid for consistency with SCCD_FIELDS. Selection and thresholds are separate. Store only the winning validation seed per configuration and replay on the exact cached rows. These are custom low-rank residual adapters, not PEFT checkpoint files. Replaying them on a different batch layout or fusing weights requires a numeric comparison and recalibration.
* **d3_prompt_pair** compares Nano's original and two-round selected prompts, using the schema from sccd_size_nano.json. Using two prompts at inference needs two forwards. The dual training variants average two BCE losses with a 0.25 probability consistency penalty but serve a single prompt. Distillation uses fixed five-epoch Mini teachers trained on other training posts only. An ablation replays the original Nano MLP counts. This study only uses the 4000-label regime because the original search consumed the full adaptation budget.
* **d3_transfer** uses one ridge vector for all domains or the sum of an out-of-domain source vector and an analytic local update. Both penalties are 1. Report source-only AP and predictions using an unmodified threshold calibrated on the two source domains in addition to targeted calibration. **d3_repeat** resamples only the target training subset 20 times for each budget. These subsets and test examples overlap.
* **d3_thread** compares BCE, a train-only alternative input that subtracts half of the same-post peer mean, top-negative pairwise loss and their combination. Average the five heads or subtract their score standard deviation from their mean. **d3_cluster** resamples intact test posts 2000 times, pairing the draws across fixed merged readouts. A no-false-positive sample will never produce a new false positive by resampling. The percentile intervals describe conditional recall variation, not a confidence guarantee for precision.
* A passing recall is missing if no calls were made or projected PPV is below 0.80. Use strict score greater than threshold. Compare seed counts alongside any conditional median. No model chosen by test performance is exported as a production default.

## Routing and artifacts

Run the cascade after all four thread experiments. It compares Edge, Lite and Nano gates followed by Mini. The budget applies to projected calibration traffic. The fixed baseline keeps Mini's original threshold, refit recalibrates Mini after gating, and blend averages the two sigmoid scores on routed samples. All denominators include the full split. Each row reports an observed projected test call fraction and a post bootstrap recall difference vs the corresponding full Mini head. The A10 replay re-runs the Nano test embeddings, reuses Nano calibration features and forms new Mini batches from admitted rows in original order. It reports both frozen and re-calibrated thresholds at 10% gate budget. Timing excludes loading, warmup and queuing. Both models must fit in device memory together.

Save outputs by revision. CPU readouts live under <revision>/<domain>/<budget>/, transfer vectors in transfer/, merged-head states in thread/, and selected low-rank states in lora/<budget>/. Use score_saved for single readouts and prompts, replay in d3_thread for merged heads, apply in d3_transfer for analytic heads and verify_d3_adapters for mixed precision replay. Use model-matched frozen weights, template, tokenizer and calibration thresholds. Logit averaging precedes the temperature-8 sigmoid for merged heads. The cascade averages probabilities after that sigmoid. All variants are research evaluations. Changing a threshold based on the reported test points would invalidate future evaluation on this split.

## Results and checks

The tracked results/d3_adapt directory contains aggregated operating points, paired transfer counts, the complete frozen cascade sweep, and live A10 replay. Generate the tabular reports from raw JSON with the following command from an empty output directory. The summarizer verifies projected precision and conditional recall against the test numerators.

```bash
python3 /path/to/FlashDecide/benchmarks/evo_ablation/summarize_d3.py --data /path/to/data/d3_adapt
```

On the SCCD split with 4000 training, 1000 validation and 5000 calibration labels, the full Mini five-MLP baseline delivered 211 TP and 5 FP at projected 5% prevalence. The 10% budget Nano and Mini score average delivered 245/3 on the original batches and 277/4 with new Mini batches and calibration. The latter projects to 91.04% positive precision at 20.98% recall. Only 10.45% of traffic would be re-scored if the conditional score distributions held. At 1% prevalence the recalibrated average delivered 128/1 and failed P80. Under that same prior the pairwise-trained Mini blended with Nano delivered 98/0 (7.42% recall). Even one false positive on 3680 negatives would push the projected precision below the desired floor. These observations are exploratory and use overlapping samples across configurations. No universal decision rule was validated.
