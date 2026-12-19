"""Opt-in scheduling for repeated offline schema evaluation on the local d3 backend."""
from dataclasses import replace

from flashdecide_protocol import BatchEvaluationResult, LayoutOrder
from ..backends.local_d3_backend import LocalD3TransformersBackend


class ScheduledD3Backend(LocalD3TransformersBackend):
    """Keep temperature out of backbone computation. Bucket only on request.

    Length sorting can change BF16 roundoff. Keep the original batch layout
    by default. Per-backend cache assumes fixed model, tokenizer and renderer.
    """

    def __init__(self, *args, length_bucketing=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.length_bucketing = length_bucketing
        self._texts_by_id = {}

    def evaluate_schema(self, schema, samples, *, return_raw_logits=True,
                        layout_order=LayoutOrder.STATE_FIRST):
        for sample in samples:
            previous = self._texts_by_id.setdefault(sample.sample_id, sample.text)
            if previous != sample.text:
                raise ValueError("A sample ID was reused for different text")
        # Approximate length avoids tokenizing twice. Restore request order by ID.
        ordered = sorted(samples, key=lambda s: len(s.text)) if self.length_bucketing else samples
        neutral = replace(schema, base_temperature=1.0, temp_scale_factor=1.0)
        raw = super().evaluate_schema(neutral, ordered, layout_order=layout_order,
                                      return_raw_logits=True).per_sample
        by_id = {}
        for sample in samples:
            key = sample.sample_id
            result = raw[key]
            if schema.effective_temperature == 1.0 and return_raw_logits:
                by_id[key] = result
            else:
                by_id[key] = self._build_branch_result(
                    result.raw_logits, schema, key, with_raw=return_raw_logits
                )
        return BatchEvaluationResult(schema_fingerprint=schema.content_fingerprint(),
                                     per_sample=by_id)
