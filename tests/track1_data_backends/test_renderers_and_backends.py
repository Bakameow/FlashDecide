"""Track 1 acceptance tests — renderers, mock/HTTP backends, reflection.

- byte-exact ``d3-code-readout-v1`` STATE_FIRST & SCHEMA_FIRST templates;
- answer-code space A..Z, AA..JT; span offsets are exact substrings;
- mock backend determinism, temperature effect, description sensitivity;
- HTTP backend: local fake server; tree-packed vs degraded single-request
  paths give identical ``BatchEvaluationResult`` within 1e-7; result cache;
- reflection backends: structured JSON parsing (incl. code fences), mock
  revisions respect immutable option_keys.
"""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Mapping

from flashdecide_evo.backends import (
    AnswerCodePromptRenderer,
    DeterministicMockDecisionBackend,
    DeterministicMockReflectionBackend,
    D3_SYSTEM_MESSAGE,
    HttpDecisionBackend,
    OptionSpanPromptRenderer,
    OpenAICompatReflectionBackend,
    answer_code_for_index,
)
from flashdecide_protocol import (
    BackendCapabilities,
    DecisionBranch,
    DecisionTreeRequest,
    LayoutOrder,
    LabeledSample,
    ReadoutBinding,
    ReadoutMode,
    SharedState,
    TypedOptionSchema,
    ViolationPair,
)


def _schema(template: str = "d3-code-readout-v1", n: int = 2, temp: float = 1.0) -> TypedOptionSchema:
    keys = ("k_a", "k_b", "k_c")[:n]
    return TypedOptionSchema(
        schema_id="t",
        version=0,
        task_instruction="Grade the input.",
        option_keys=keys,
        option_weights={k: (1.0 if i == 0 else 0.0) for i, k in enumerate(keys)},
        option_descriptions={k: f"Desc {k}" for k in keys},
        readout=ReadoutBinding(
            mode=ReadoutMode.ANSWER_CODE,
            answer_codes={k: answer_code_for_index(i) for i, k in enumerate(keys)},
            template_id=template,
        ),
        base_temperature=temp,
    )


class TestRenderers(unittest.TestCase):
    def test_d3_template_state_first_byte_exact(self) -> None:
        rendered = AnswerCodePromptRenderer().render("Some state text.", _schema(n=2), LayoutOrder.STATE_FIRST)
        expected_user = (
            "State:\nSome state text.\n\n"
            "Question:\nGrade the input.\n\n"
            "Options:\nA: k_a: Desc k_a\nB: k_b: Desc k_b\n\n"
            "Reply with only the code of the best option."
        )
        self.assertEqual(
            rendered.full_text, f"{D3_SYSTEM_MESSAGE}\n\n{expected_user}"
        )
        self.assertEqual(rendered.trunk_text, f"{D3_SYSTEM_MESSAGE}\n\nState:\nSome state text.\n\nQuestion:\nGrade the input.")
        self.assertTrue(rendered.branch_suffix_text.startswith("\n\nOptions:"))
        self.assertEqual(rendered.option_answer_codes, {"k_a": "A", "k_b": "B"})

    def test_d3_template_schema_first_and_empty_state(self) -> None:
        rendered = AnswerCodePromptRenderer().render("", _schema(n=2), LayoutOrder.SCHEMA_FIRST)
        self.assertIn("(empty)", rendered.full_text)
        head = rendered.full_text.split("\n\n")
        self.assertEqual(head[1], "Options:\nA: k_a: Desc k_a\nB: k_b: Desc k_b")
        self.assertEqual(head[2], "Question:\nGrade the input.")

    def test_answer_code_space(self) -> None:
        self.assertEqual(answer_code_for_index(0), "A")
        self.assertEqual(answer_code_for_index(25), "Z")
        self.assertEqual(answer_code_for_index(26), "AA")
        self.assertEqual(answer_code_for_index(51), "AZ")
        # Exactly 255 codes (indices 0..254); the doc's "AA..JT" label is
        # approximate — the arithmetic space of 255 codes ends at "IU".
        self.assertEqual(answer_code_for_index(254), "IU")
        codes = [answer_code_for_index(i) for i in range(255)]
        self.assertEqual(len(set(codes)), 255)
        with self.assertRaises(ValueError):
            answer_code_for_index(255)

    def test_span_renderer_offsets_exact(self) -> None:
        rendered = OptionSpanPromptRenderer().render("state body", _schema(n=3), LayoutOrder.STATE_FIRST)
        self.assertIsNotNone(rendered.option_char_spans)
        suffix = rendered.branch_suffix_text
        for span in rendered.option_char_spans:
            fragment = suffix[span.start_offset : span.end_offset]
            self.assertTrue(fragment.startswith(span.option_key + ":"))
            self.assertIn(span.option_key, fragment)


class TestMockBackend(unittest.TestCase):
    def test_deterministic_and_cache_consistent(self) -> None:
        backend = DeterministicMockDecisionBackend()
        schema = _schema(n=3)
        samples = [
            LabeledSample("a", "positive leaning text alpha", "k_a", True),
            LabeledSample("b", "other leaning text beta", "k_b", False),
        ]
        r1 = backend.evaluate_schema(schema, samples)
        r2 = backend.evaluate_schema(schema, samples)
        for sid in r1.per_sample:
            self.assertEqual(r1.per_sample[sid].probs, r2.per_sample[sid].probs)
        for res in r1.per_sample.values():
            self.assertAlmostEqual(sum(res.probs.values()), 1.0, places=9)

    def test_temperature_flattens(self) -> None:
        backend = DeterministicMockDecisionBackend()
        cold = backend.evaluate_schema(_schema(temp=1.0), [LabeledSample("x", "sample text", "k_a", True)])
        hot = backend.evaluate_schema(_schema(temp=5.0), [LabeledSample("x", "sample text", "k_a", True)])
        ent = lambda p: -sum(v * __import__("math").log(max(v, 1e-12)) for v in p.values())
        self.assertGreater(ent(hot.per_sample["x"].probs), ent(cold.per_sample["x"].probs))

    def test_description_revision_moves_probs(self) -> None:
        backend = DeterministicMockDecisionBackend()
        sample = LabeledSample("x", "sample text", "k_a", True)
        before = backend.evaluate_schema(_schema(), [sample]).per_sample["x"].target_prob
        revised = _schema().with_revision(option_descriptions={"k_a": "Very different focus.", "k_b": "Other."})
        after = backend.evaluate_schema(revised, [sample]).per_sample["x"].target_prob
        self.assertNotAlmostEqual(before, after, places=6)


class _FakeServer(BaseHTTPRequestHandler):
    """Serves /v1/capabilities and /v1/decisions for both execution modes."""

    tree_mode = True
    calls: list[tuple[str, dict]] = []
    lock = threading.Lock()

    def _send(self, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/v1/capabilities":
            self._send(
                {
                    "supports_tree_packing": type(self).tree_mode,
                    "returns_raw_option_logits": True,
                }
            )
        else:
            self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length))
        with type(self).lock:
            type(self).calls.append((self.path, request))
        # Deterministic scorer mirroring the mock backend's semantics.
        import hashlib, math

        def score(text: str, schema: dict) -> dict:
            raw = {}
            for key in schema["option_keys"]:
                salt = hashlib.sha256(f"{key}:{schema['option_descriptions'][key]}".encode()).hexdigest()[:8]
                raw[key] = (
                    int.from_bytes(hashlib.sha256((salt + text).encode()).digest()[:4], "little")
                    / 0xFFFFFFFF
                )
            return raw

        results = []
        for branch in request["branches"]:
            schema = branch["schema"]
            text = request["shared_state"]["content"] + (branch.get("rendered_suffix") or "")
            raw = score(text, schema)
            temp = schema.get("base_temperature", 1.0) * schema.get("temp_scale_factor", 1.0)
            vals = [raw[k] / temp for k in schema["option_keys"]]
            top = max(vals)
            exps = [math.exp(v - top) for v in vals]
            total = sum(exps)
            weights = schema["option_weights"]
            probs = {k: exps[i] / total for i, k in enumerate(schema["option_keys"])}
            results.append(
                {
                    "branch_id": branch["branch_id"],
                    "probs": probs,
                    "target_prob": sum(float(weights[k]) * probs[k] for k in schema["option_keys"]),
                    "raw_logits": raw,
                }
            )
        self._send({"results": results, "prefix_cache_hit": False})


class TestHttpBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.httpd = HTTPServer(("127.0.0.1", 0), _FakeServer)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _request(self, n_branches: int = 4) -> DecisionTreeRequest:
        return DecisionTreeRequest(
            shared_state=SharedState(content="shared trunk content"),
            branches=tuple(
                DecisionBranch(
                    branch_id=f"b{i}",
                    schema=_schema(n=3, temp=1.0 + 0.1 * i),
                    rendered_suffix=f" suffix {i} for the branch",
                )
                for i in range(n_branches)
            ),
        )

    def test_tree_packed_equals_degraded_within_1e_7(self) -> None:
        base = f"http://127.0.0.1:{self.port}"
        req = self._request()
        _FakeServer.tree_mode = True
        _FakeServer.calls.clear()
        packed_backend = HttpDecisionBackend(base)
        packed = packed_backend.decide_tree(req)
        self.assertEqual(len(packed.results), 4)
        # Exactly one POST for the packed execution.
        self.assertEqual(sum(1 for path, _ in _FakeServer.calls if path == "/v1/decisions"), 1)

        _FakeServer.tree_mode = False
        _FakeServer.calls.clear()
        degraded_backend = HttpDecisionBackend(base)
        degraded = degraded_backend.decide_tree(req)
        # One POST per branch on the degraded path.
        self.assertEqual(sum(1 for path, _ in _FakeServer.calls if path == "/v1/decisions"), 4)

        for a, b in zip(packed.results, degraded.results):
            self.assertEqual(a.branch_id, b.branch_id)
            for key in a.probs:
                self.assertLessEqual(abs(a.probs[key] - b.probs[key]), 1e-7)
            self.assertLessEqual(abs(a.target_prob - b.target_prob), 1e-7)

    def test_result_cache(self) -> None:
        base = f"http://127.0.0.1:{self.port}"
        _FakeServer.tree_mode = True
        backend = HttpDecisionBackend(base, renderer=AnswerCodePromptRenderer())
        schema = _schema(n=2)
        samples = [LabeledSample("s1", "text one", "k_a", True)] * 3
        _FakeServer.calls.clear()
        result = backend.evaluate_schema(schema, samples)
        # Verify the rendered trunk (including State & Question/Task instruction) was sent.
        posted = [payload for path, payload in _FakeServer.calls if path == "/v1/decisions"]
        self.assertEqual(len(posted), 1)
        assembled = posted[0]["shared_state"]["content"] + (posted[0]["branches"][0]["rendered_suffix"] or "")
        self.assertIn("Question:\nGrade the input.", assembled)
        self.assertIn("State:\ntext one", assembled)
        _FakeServer.calls.clear()
        again = backend.evaluate_schema(schema, samples)
        self.assertEqual(
            sum(1 for path, _ in _FakeServer.calls if path == "/v1/decisions"), 0
        )
        self.assertEqual(result.per_sample["s1"].probs, again.per_sample["s1"].probs)


class TestReflectionBackends(unittest.TestCase):
    def test_openai_compat_parses_fenced_json(self) -> None:
        captured = {}

        class FakeBackend(OpenAICompatReflectionBackend):
            def _chat(self, system: str, user: str, *, json_mode: bool = True) -> str:
                captured["system"], captured["user"] = system, user
                return (
                    "Sure, here is the proposal:\n```json\n"
                    + json.dumps(
                        {
                            "diagnoses": [
                                {
                                    "neg_sample_id": "n1",
                                    "pos_sample_id": "p1",
                                    "pos_discriminative_evidence": "evidence",
                                    "neg_false_trigger_cause": "cause",
                                    "proposed_clause_adjustment": "adjust",
                                }
                            ],
                            "revised_schema": _schema().with_revision(
                                option_descriptions={"k_a": "Narrower.", "k_b": "Other."}
                            ).to_dict(),
                            "rationale_summary": "ok",
                        }
                    )
                    + "\n```"
                )

        proposal = FakeBackend("http://unused", model="m").diagnose_and_revise(
            _schema(),
            [
                ViolationPair(
                    neg_sample=LabeledSample("n1", "neg text", "k_b", False),
                    pos_sample=LabeledSample("p1", "pos text", "k_a", True),
                    neg_target_prob=0.7,
                    pos_target_prob=0.3,
                    raw_margin=0.4,
                    effective_margin=0.4,
                )
            ],
            {"n_pairs": 1},
        )
        self.assertEqual(proposal.diagnoses[0].neg_sample_id, "n1")
        self.assertEqual(proposal.revised_schema.option_descriptions["k_a"], "Narrower.")
        self.assertEqual(tuple(proposal.revised_schema.option_keys), ("k_a", "k_b"))

    def test_mock_reflection_revision_and_crossover(self) -> None:
        mock = DeterministicMockReflectionBackend()
        schema = _schema(n=2)
        pairs = [
            ViolationPair(
                neg_sample=LabeledSample("n1", "alpha beta", "k_b", False),
                pos_sample=LabeledSample("p1", "alpha gamma delta", "k_a", True),
                neg_target_prob=0.8,
                pos_target_prob=0.2,
                raw_margin=0.6,
                effective_margin=0.6,
            )
        ]
        proposal = mock.diagnose_and_revise(schema, pairs, {"n_pairs": 1})
        self.assertEqual(tuple(proposal.revised_schema.option_keys), tuple(schema.option_keys))
        self.assertNotEqual(
            proposal.revised_schema.option_descriptions["k_a"], schema.option_descriptions["k_a"]
        )
        cross = mock.crossover(schema, schema.with_revision(option_descriptions={"k_a": "Alt.", "k_b": "Desc k_b"}), [0.4], [0.5])
        self.assertEqual(tuple(cross.revised_schema.option_keys), tuple(schema.option_keys))


class TestLocalD3BackendContract(unittest.TestCase):
    def test_prompt_encoding_no_duplicate_system_and_cache(self) -> None:
        from flashdecide_evo.backends.local_d3_backend import LocalD3TransformersBackend

        backend = object.__new__(LocalD3TransformersBackend)
        backend._torch = None
        backend.device = "cpu"
        backend.batch_size = 2
        backend.template_id = "d3-code-readout-v1"
        backend.renderer = AnswerCodePromptRenderer()
        backend._cache = {}
        backend._uses_dedicated_readout = True
        backend._checkpoint_temperature = 1.0

        seen_messages = []
        runtime_calls = []

        class _FakeTok:
            chat_template = "fake"

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                seen_messages.append(messages)
                return "\n---\n".join(f"{m['role']}:{m['content']}" for m in messages)

            def encode(self, text, add_special_tokens=False):
                return [ord(ch) % 97 for ch in text[:32]]

        class _FakeTensor:
            def __init__(self, rows):
                self._rows = rows

            def detach(self):
                return self

            def float(self):
                return self

            def cpu(self):
                return self

            def tolist(self):
                return self._rows

        class _FakeD3Runtime:
            def logits(self, sequences, counts):
                runtime_calls.append((len(sequences), list(counts)))
                return _FakeTensor([[1.5, 0.5] + [-1e9] * 253 for _ in sequences])

        backend.tokenizer = _FakeTok()
        backend._d3_runtime = _FakeD3Runtime()

        # Model-agnostic pack schema ("chatml_decision_v1") must auto-bind to d3-code-readout-v1
        schema = _schema(template="chatml_decision_v1", n=2)
        samples = [
            LabeledSample("s1", "hello state 1", "k_a", True),
            LabeledSample("s2", "hello state 2", "k_b", False),
            LabeledSample("s3", "hello state 3", "k_a", True),
        ]
        res1 = backend.evaluate_schema(schema, samples)
        self.assertEqual(len(seen_messages), 3)
        # System message appears exactly once in role=system, NOT duplicated inside role=user!
        self.assertEqual(seen_messages[0][0], {"role": "system", "content": D3_SYSTEM_MESSAGE})
        self.assertFalse(seen_messages[0][1]["content"].startswith(D3_SYSTEM_MESSAGE))
        self.assertIn("State:\nhello state 1", seen_messages[0][1]["content"])
        self.assertIn("Question:\nGrade the input.", seen_messages[0][1]["content"])
        # 3 samples with batch_size=2 -> 2 batched runtime calls (2, 1)
        self.assertEqual(runtime_calls, [(2, [2, 2]), (1, [2])])
        # Second call hits cache -> zero extra runtime calls
        res2 = backend.evaluate_schema(schema, samples)
        self.assertEqual(len(runtime_calls), 2)
        self.assertAlmostEqual(res1.per_sample["s1"].target_prob, res2.per_sample["s1"].target_prob, places=9)


if __name__ == "__main__":
    unittest.main()
