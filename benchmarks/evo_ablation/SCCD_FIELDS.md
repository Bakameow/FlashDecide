# SCCD field-level pooling with one shared forward

Use the checkpoint and comment-only caches in [SCCD_LAYERS.md](SCCD_LAYERS.md)
and the post and both context caches in [SCCD_CONTEXT.md](SCCD_CONTEXT.md).
No adapter, role input, external encoder or second inference branch is needed.
Use the original batch size 32. From the repository root run

```bash
args=(--data "$data" --model-path "$model" --cache ../data/sccd_cache --pack domain_packs/shared_moderation_cn.json)
python3 "$bench/sccd_fields.py" "${args[@]}"
for mode in control post both; do
  OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python3 "$bench/run_sccd_fields.py" \
    "${args[@]}" --mode "$mode" --out "$out/sccd_fields_$mode.json"
done
```

The extractor needs only the new layer-24 vectors. It exits immediately
after that layer, verifies exact equality of the whole-prompt mean against
the previous cache on every chunk and pairs the results with the final token
already cached for the identical input. Online these representations could be
taken from a single pass. The benchmark does not implement a serving engine.

## Readout comparisons

All inputs use the same D3 chat renderer. The post field is cropped to 180
characters. The optional direct parent uses 120 characters and the same
temporal and split checks as the previous experiment. The comment is complete.
No display names exist in this dataset. All field positions attend to the
full input. Build half-open character spans from the component string lengths,
align by character offsets on the full chat and verify the backend IDs.
Include any token overlapping a body, reject overlap between fields, exclude
padding and positions entirely outside a body. Where no parent is usable,
reuse post-only features and represent the missing field as zero. Cache audit
counts are post, parent, comment, boundary-crossing and total tokens in
that order. The both arm stores only changed rows.

* raw_mean_linear and raw_mean_mlp pass a plain layer-32 mean of every
  non-padding token directly to a linear head or a 64-hidden-unit GELU MLP.
  This tests the readout design on frozen D3, not a trained ModernBERT model.
  The input includes the entire template. mean_linear and mean_mlp add
  per-example L2 normalization and training-column scaling.
* last_mlp uses the last token of layer 32. global24_last joins the whole
  layer-24 mean and the final token. fusion is the prior pruning-compatible
  four-vector baseline. All three use standardized features. Verify all
  earlier fusion thresholds and counts before reporting.
* concat joins layer-24 field means and the layer-32 final token, followed by
  the same MLP. Standardize each field using only present training rows.
  Each projected variant first maps each vector from 2560 to 256 dimensions
  via one shared bias-free projection and GELU. project concatenates these
  outputs. interact appends elementwise product and absolute difference for
  the comment and each present context field. gate adds each context vector
  to the comment with an independent feature-wise sigmoid gate conditioned
  on the projected comment and that field, then appends the final token.
  A zero parent contributes neither a difference nor a residual. Post-only
  models omit that branch altogether. Layer-32 mean methods need all output
  positions. Field methods can use last-layer pruning but use dense caches.

## Evaluation

The sample split, MLP and optimizer follow SCCD_LAYERS.md. Keep 4000 training,
1000 validation, 5000 calibration and 5000 test labels, post-disjoint. Change
only training seeds 42 through 46. Pick checkpoints by validation rank at
epochs 1, 2, 5, 10 or 20. Freeze each head, fit a separate cutoff per prior
on calibration, and report projected precision and raw test counts. Qualified
recall is null if no positive call or PPV below 0.8. Reuse the global cutoff
for implicit and valid-parent slices. The previous dual-pass comparison is
the blend_post entry of replace_mean32 from sccd_context_ablation.json.
Comparisons are descriptive on reused test posts. Multiple seeds do not
measure generalization to new topics.

The additional raw_last_linear and raw_last_mlp controls use the unscaled
final token. last_linear is the linear counterpart of last_mlp. These
additional controls were included to isolate preprocessing differences
after inspecting the initial mean vs last-token comparison. All other
comparisons share the same training procedure. Per-seed operating points
are retained for all four priors, including failed precision gates.
