# SCCD context ablation

Use the pinned checkpoint, data hashes, PYTHONPATH and shell variables in
[SCCD.md](SCCD.md) and the comment-only D3 caches from
[SCCD_LAYERS.md](SCCD_LAYERS.md). No external encoder, adapter or body mask
is needed. Run from the repository root with the same revision and batch 32.

```bash
args=(--data "$data" --model-path "$model" --cache ../data/sccd_cache --pack domain_packs/shared_moderation_cn.json)
python3 "$bench/sccd_context.py" "${args[@]}"
OPENBLAS_NUM_THREADS=1 python3 "$bench/run_sccd_context.py" "${args[@]}" \
  --out "$out/sccd_context_ablation.json"
```

The optional --modes parent extraction with --parent-only evaluation can
check the two comment/parent arms first. Private caches resume at chunk
boundaries. Preserve the original model, renderer and tokenization in a
given cache. The printed row counts are incremental. All arms retain the
same targets, including rows without a usable parent.

## Inputs

The only changes are fields prepended to the existing comment. Field names
and character limits are in domain_packs/sccd_context_fields.json. Use up
to 180 characters of the original post, 120 of the direct parent, both in
that order, or neither. Extract only raw text. Parent links require unique
target and parent IDs, the same post, distinct IDs, nonempty text and a
strictly earlier nonnegative comment time. Reject same timestamps. Do not
infer links from user mentions, follow multiple hops, or use future replies.
Filter parent text matching normalized target text in a different partition.
For an unusable parent, reuse the exact comment or post features for that
row. A new classification head and threshold are still fitted for each
arm. With parent-only augmentation, rows without a parent can therefore
change predictions. Cache only changed rows and check their original order.
Changed rows may have different padding and BF16 roundoff.

## Design

Use the original SCCD 4000 training, 1000 validation, 5000 calibration and
5000 test comments, disjoint by post. Each context arm independently fits
the same GELU MLP with 64 hidden units on frozen D3 features. The two inputs
are full_fusion (last16, mean16, last32, mean32) and replace_mean32 (last16,
mean16, last32, mean24). Means cover the entire nonpadding prompt. The latter
can use last-layer pruning, but all measurements here use dense inference.
Repeat head initialization, shuffling and dropout seeds 42 to 46. Select
epochs on validation only, as in [SCCD_TEXTPOOL.md](SCCD_TEXTPOOL.md).
Verify the thresholds and raw test counts of both comment-only heads against
that prior experiment. No tuning on a test slice. No LoRA.

For each assumed violation rate, fit the cutoff maximizing recall at
projected positive PPV >= 0.80 on calibration. Retain raw counts, projected
PPV, raw recall and null qualified recall for failures on the fixed test
partition. Apply the same cutoff to implicit and linked slices. Slice counts
do not establish that precision within a slice meets the floor. Also record
separate cutoffs chosen by calibration FPR caps and average precision on
the observed test mix. Resample all test posts with replacement 2000 times
using common draws for paired raw recall differences from comment-only.
This measures variation conditional on fitted models and cutoffs. It cannot
model unobserved errors, new topics, annotation uncertainty or release traffic.

## Exploratory score combinations

After observing the first parent-only results, add three fixed equal-weight
averages of the original and augmented sigmoid(logit/8) scores. Each branch
uses the same seed and head design but different fitted parameters. Use the
original score alone for the parent blend when a parent is unavailable.
Fit new thresholds on the corresponding calibration blend. These variants
would need two backbone passes on augmented rows unless scores are cached.
They are follow-up diagnostics, without a new independent test partition.

Compute AP on all test targets, on valid-link targets and on the union of
implicit positives and normal negatives (explicit positives excluded).
These AP values use each slice's observed prevalence. Compare only within
the same slice. Calibrate no slice-specific cutoffs.

## Anonymous author relations

The final experiment includes an additional arm. After preparing the three
augmented inputs above, generate the sparse identity-relation features, then
run the comparison with --authors to include them in the combined JSON.

```bash
python3 "$bench/sccd_context.py" "${args[@]}" --modes roles
OPENBLAS_NUM_THREADS=1 python3 "$bench/run_sccd_context.py" "${args[@]}" \
  --authors --out "$out/sccd_context_ablation.json"
```

SCCD exposes anonymous IDs and lacks display names. Compare nonempty IDs
only. Add human-readable flags to the post plus parent arm when the current
commenter is the post author, the parent commenter is the post author, or
the commenter replies to themselves. Suppress parent-dependent flags for
unusable links. Never send IDs, labels or engagement to the model. Reuse
unaltered features for all other comments.

The role arm is trained and calibrated independently. Its paired comparison
to the both arm includes head and threshold changes. For a second check,
use the exact same role-trained head, standardization and threshold with
the flags removed from the affected test inputs. Record role_off_tp and
role_off_fp on those rows only, and direct_flips. Require no decision changes
outside the affected rows. This ablation does not measure nickname semantics.
