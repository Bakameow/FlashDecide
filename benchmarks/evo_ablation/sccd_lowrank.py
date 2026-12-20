"""Paired frozen vs rank-eight BGE query/value updates with identical head training."""

from pathlib import Path

if __package__:
    from . import sccd_external as ext
else:
    import sccd_external as ext


def rank_score(scores, y):

    pos = scores[y]
    top = scores[~y].topk(max(1, (int((~y).sum()) + 99) // 100)).values
    diff = pos[:, None] - top
    return ((diff > 0).float() + 0.5 * (diff == 0).float()).mean().item()


def run(parts, tok, path, adapt):
    import torch
    from torch import nn
    from transformers import AutoModel

    class Update(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer
            self.a = nn.Linear(layer.in_features, 8, bias=False)
            self.b = nn.Linear(8, layer.out_features, bias=False)
            nn.init.zeros_(self.b.weight)

        def forward(self, x):
            return self.layer(x) + 2 * self.b(self.a(x))

    torch.manual_seed(42)
    model = AutoModel.from_pretrained(path, local_files_only=True).requires_grad_(False)
    head = nn.Linear(model.config.hidden_size, 1).cuda()
    if adapt:
        count = 0
        for parent in list(model.modules()):
            for key in ("query", "value"):
                layer = getattr(parent, key, None)
                if isinstance(layer, nn.Linear):
                    setattr(parent, key, Update(layer))
                    count += 1
        if count != 8:
            raise ValueError("Unexpected target layers")
    model.cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": head.parameters(), "lr": 0.002}, {"params": params, "lr": 0.0005}],
        weight_decay=0.01,
    )

    def forward(rows):
        inputs = tok(
            ext.texts(rows),
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to("cuda")
        h = model(**inputs).last_hidden_state[:, 0]
        return head(h).flatten()

    @torch.no_grad()
    def predict(rows):
        model.eval()
        return torch.cat(
            [forward(rows[i : i + 32]).cpu() for i in range(0, len(rows), 32)]
        )

    val = torch.tensor([r.is_positive for r in parts["val"]])
    named = {
        **dict(model.named_parameters()),
        **{"head." + k: v for k, v in head.named_parameters()},
    }
    trainable = {k: v for k, v in named.items() if v.requires_grad}
    info = {"parameters": sum(v.numel() for v in trainable.values()), "ranks": []}
    best = -1
    for epoch in range(1, 5):
        torch.manual_seed(42 + epoch)
        model.train()
        train = parts["train"]
        order = torch.randperm(len(train)).tolist()
        for i in range(0, len(order), 32):
            rows = [train[j] for j in order[i : i + 32]]
            opt.zero_grad(set_to_none=True)
            logits = forward(rows)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, logits.new_tensor([r.is_positive for r in rows])
            )
            loss.backward()
            nn.utils.clip_grad_norm_(trainable.values(), 1.0)
            opt.step()
        rank = rank_score(predict(parts["val"]), val)
        print(adapt, epoch, rank, flush=True)
        info["ranks"].append(rank)
        if rank > best:
            best = rank
            info["epoch"] = epoch
            saved = {k: v.detach().clone() for k, v in trainable.items()}
    with torch.no_grad():
        for k, v in trainable.items():
            v.copy_(saved[k])
    return {"info": info, **{k: predict(parts[k]) for k in ("cal", "test")}}


def main():
    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(4)
    parser = ext.data.arguments()
    parser.add_argument("--external", type=Path, required=True)
    args = parser.parse_args()
    parts = ext.data.partition(args.data)
    tok = AutoTokenizer.from_pretrained(args.external, local_files_only=True)
    for mode in ("frozen", "lora"):
        target = (
            ext.external_root(args, parts["train"], args.external) / f"{mode}_v1.pt"
        )
        target.parent.mkdir(exist_ok=True, parents=True)
        if target.exists():
            continue
        result = run(parts, tok, args.external, mode == "lora")
        result["keys"] = {
            k: ext.external_root(args, rows, args.external).parent.name
            for k, rows in parts.items()
        }
        torch.save(result, target.with_suffix(".tmp"))
        target.with_suffix(".tmp").replace(target)


if __name__ == "__main__":
    main()
