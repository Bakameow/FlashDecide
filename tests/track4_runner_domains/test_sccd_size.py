import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from benchmarks.evo_ablation import run_sccd_size as size


class SizeTests(TestCase):
    def test_compatible_shared_options(self):
        pack = json.loads(
            (size.ctx.FIELDS.parent / "shared_moderation_cn.json").read_text()
        )
        schema, mapped = size.prepare(pack)
        self.assertEqual(tuple(mapped["clauses"]), tuple(schema.option_keys))
        source = json.loads((size.ctx.FIELDS.parent / "sccd_cn.json").read_text())
        for i, key in enumerate(schema.option_keys):
            other = source["initial_schema"]["option_keys"][i]
            self.assertEqual(mapped["clauses"][key], source["clauses"][other])

    @skipUnless(find_spec("torch"), "torch unavailable")
    def test_portable_readout(self):
        import torch
        from torch import nn

        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(2)
            for width in [1024, 2560]:
                raw = torch.randn(4, width)
                z = size.layers.standardize({"train": raw})["train"]
                std, mu = torch.std_mean(
                    nn.functional.normalize(raw, dim=1), dim=0, unbiased=False
                )
                for kind in size.HEADS:
                    net = (
                        nn.Linear(width, 1)
                        if kind == "linear"
                        else nn.Sequential(
                            nn.Linear(width, 64),
                            nn.GELU(),
                            nn.Dropout(0.2),
                            nn.Linear(64, 1),
                        )
                    )
                    net.eval()
                    path = Path(tmp) / "readout.pt"
                    torch.save(
                        {
                            "kind": kind,
                            "weights": net.state_dict(),
                            "mu": mu,
                            "scale": std.clamp_min(1e-6),
                        },
                        path,
                    )
                    with torch.no_grad():
                        expected = size.layers.prob({"scores": net(z).flatten()})[
                            "scores"
                        ]
                    self.assertEqual(expected, size.score_head(path, raw))
