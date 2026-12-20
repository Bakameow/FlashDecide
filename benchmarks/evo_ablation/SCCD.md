# SCCD recall at a precision floor

This benchmark uses the comment labels from [SCCD](https://github.com/STAIR-BUPT/SCCD)
([COLING 2025](https://aclanthology.org/2025.coling-main.639/)). The unit is a
comment classified as cyberbullying. Neither user attributes, future replies,
gold tags nor the post-level severity are prompt inputs. The optional context
is the first 180 characters of the original post. This task is narrower than a
general platform policy on unfriendly content.

## Reproduce on uburst209

Use the model, Python environment and PYTHONPATH in [REPRODUCE.md](REPRODUCE.md).
From the repository root run the following commands. The raw files are kept
outside Git. The reference run used the hashes below.

```bash
source ../jev/.venv/bin/activate
export HF_HUB_OFFLINE=1
export PYTHONPATH=.:packages/flashdecide-protocol/src:packages/flashdecide-evo/src:packages/flashdecide-accel/src
model="$HOME/.cache/huggingface/hub/models--vllm-sr--d3-mini/snapshots/bd0090dd758d32ba59ef5c749910a8e87fc4391f"
bench=benchmarks/evo_ablation
data=../data/sccd
out=$(mktemp -d)
# To obtain fresh copies, use a new directory instead of the shared cache.
# data=$(mktemp -d)
# for f in comments posts; do
#   curl -fL "https://raw.githubusercontent.com/STAIR-BUPT/SCCD/main/$f.csv" -o "$data/$f.csv"
# done
(cd "$data" && sha256sum -c - <<'HASH'
641b0ca36ed7948c48f7b4b0a02cc61bf7f631919239a162fbd3ce91fe0b15dc  comments.csv
bd576424b7c16205116a32ea1ee53edd8a80786c524dfff83209d5536918c23d  posts.csv
HASH
)
python3 "$bench/run_sccd.py" --data "$data" --model-path "$model" --floor 0.80 \
  --rounds 2 --sizes 240 60 1500 --json-out "$out/sccd_comment.json"
python3 "$bench/run_sccd.py" --data "$data" --model-path "$model" --floor 0.80 \
  --context --rounds 2 --sizes 240 60 1500 --json-out "$out/sccd_context.json"
python3 "$bench/run_sccd_pair.py" --data "$data" --model-path "$model" \
  --json-out "$out/sccd_pair.json"
```

## Reading the results

* The loader removes unlinked comments, then duplicate identifiers and repeated
  NFKC/case/whitespace-normalized comment bodies, with deterministic ordering.
  It hashes original post IDs into pool, validation and test partitions before
  sampling rows. No label balancing is done. The 40 anchors are part of the
  240-row pool. The input variants use identical comment IDs. The post split
  does not guarantee distinct authors.
* Candidate scoring uses three whole-post folds of the pool. Fit a threshold on
  two folds, apply it on the other fold and aggregate the out-of-fold decisions.
  Rank qualified candidates by recall, AUROC and shorter text. For the pool
  winner, refit the threshold on the full pool and compare validation recall
  only if validation precision meets the floor. Keep the initial prompt as a
  fallback. A failed gate must not be interpreted as deployment approval.
* The primary policy searches all distinct pool score boundaries, keeps equal
  scores together, maximizes TP subject to precision >= 0.80 and breaks ties
  by higher precision. Predict positive when score > threshold. No feasible
  threshold means abstain, with precision and qualified recall undefined.
  Test precision below the floor means a failed operating point even if
  raw recall is high. Test data are never used to refit the threshold.
* The separate Wilson sensitivity analysis uses a one-sided 90% lower bound
  on pool precision for threshold selection. It provides no coverage guarantee
  after selection. The exploratory paired baseline averages both initial
  scores and needs two model inputs. Its second-pass count is a mathematical
  bound using probabilities in [0, 1], not a measured serving speedup.
* Bootstrap intervals resample test posts 2,000 times with a fixed model and
  threshold. They exclude training variability and distribution shifts.
  Implicit and sarcastic positives can overlap. Do not sum subgroup counts.
* For preformatted independent JevBench rows, the general evolution CLI accepts
  `--precision-floor 0.80` with a fresh WAL. It keeps the input label mix and
  activates bounded search. Use the dedicated SCCD benchmark for grouped data.
  Precision depends on prevalence, so the calibration pool should represent
  the intended traffic. With no precision flag, existing F-beta behavior remains.

The archived experiment first cached the initial schema scores in the three
partitions, verified schema and partition fingerprints, then ran the same fixed
two-round search. Only the pool and validation rows participate in that search.
The paired analysis was added after reviewing the initial baseline. Scores and
raw records are excluded from the repository. In the search trace, a zero value
for pool_oof_recall_at_precision is the rejection score for an unmet floor.
It does not imply that all positive samples were missed.

## Rare positive traffic

The positive class is CB. In each initial_sparse row, unadjusted_test
projects the original operating point to the target class prior. The test
field projects the result after reselecting the threshold on the pool only.
Precision is the raw sample PPV and projected_precision assumes invariant
class-conditional score distributions. The met flag and qualified_recall
inside these rows use projected precision. Zero pool false positives do not
imply zero population risk. The independent negative sample count assumes
zero observed false positives, fixed recall, fixed threshold and a one-sided
95% exact binomial upper limit. It excludes clustering and model selection.

The archived runs searched text at the dataset mix, retained the seed and
then swept four target priors for the frozen text. For new searches that
use the target rate during candidate generation, screening and acceptance,
use e.g. `--floor 0.80 --target-prevalence 0.01` on run_sccd.py. Read
selection_target for that operating point. For the general evolution CLI
use `--precision-floor 0.80 --target-prevalence 0.01`. The rate is the
positive fraction at the model input, not the false positive rate.
