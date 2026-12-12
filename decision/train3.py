"""Train the three reported heads (Choice / Noul / Score) plus the auxiliary legality head.

Screening-friendly: every method is a flag, so a run is one command and one JSON result.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision.data import DIRECTIONS, load_rows  # noqa: E402
from decision.feats import make_feats  # noqa: E402
from decision.model import DecisionModel, build_config, load_backbone  # noqa: E402


def build_tokenizer(weights_dir: str | Path) -> PreTrainedTokenizerFast:
    return PreTrainedTokenizerFast(
        tokenizer_file=str(Path(weights_dir) / "tokenizer.json"),
        pad_token="<|endoftext|>", eos_token="<|im_end|>",
        bos_token="<|im_start|>", unk_token="<|endoftext|>",
    )


class DecisionDataset(torch.utils.data.Dataset):
    def __init__(self, split_dir: Path, label_dir: Path, split: str, tokenizer, max_len: int = 256):
        self.rows = load_rows(split_dir / f"{split}.jsonl")
        self.labels = json.loads((label_dir / f"{split}.json").read_text(encoding="utf-8"))
        assert len(self.rows) == len(self.labels)
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row, lab = self.rows[i], self.labels[i]
        enc = self.tok(row["state"], truncation=True, max_length=self.max_len, padding=False)
        size = float(lab["size"])
        pos, goal = lab["position"], lab["goal"]
        delta = make_feats(pos, goal, lab["size"], None, 80, 80)
        gold = [1.0 if row["gold"][d] else 0.0 for d in DIRECTIONS]
        p_bad = [s["p_bad"] for s in lab["score"]]
        return {
            "ids": enc["input_ids"],
            "choice": lab["choice"],
            "noul": float(lab["noul"]),
            "score": p_bad,
            "safety": gold,
            "delta": delta,
            "len": len(enc["input_ids"]),
        }


def collate(batch, pad_id: int):
    m = max(b["len"] for b in batch)
    ids = torch.full((len(batch), m), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), m), dtype=torch.long)
    for i, b in enumerate(batch):
        t = torch.tensor(b["ids"], dtype=torch.long)
        ids[i, : len(t)] = t
        mask[i, : len(t)] = 1
    return {
        "ids": ids, "mask": mask,
        "choice": torch.tensor([b["choice"] for b in batch], dtype=torch.long),
        "noul": torch.tensor([b["noul"] for b in batch], dtype=torch.float32),
        "score": torch.tensor([b["score"] for b in batch], dtype=torch.float32),
        "safety": torch.tensor([b["safety"] for b in batch], dtype=torch.float32),
        "delta": torch.tensor([b["delta"] for b in batch], dtype=torch.float32),
    }


def expected_level(score_logits: torch.Tensor) -> torch.Tensor:
    """Expected risk level in [0, 4] from the 5-level ordered distribution."""
    p = torch.softmax(score_logits, dim=-1)
    levels = torch.arange(p.size(-1), device=p.device, dtype=p.dtype)
    return (p * levels).sum(dim=-1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    n = 0
    choice_hit = noul_brier = score_mae = safety_hit = 0.0
    for b in loader:
        out = model(b["ids"].to(device), b["mask"].to(device), b["delta"].to(device))
        bs = b["ids"].size(0)
        n += bs
        choice_hit += (out["choice_logits"].argmax(-1).cpu() == b["choice"]).sum().item()
        p_noul = torch.sigmoid(out["noul_logit"]).cpu()
        noul_brier += ((p_noul - b["noul"]) ** 2).sum().item()
        pred_level = expected_level(out["score_logits"]).cpu()
        score_mae += (pred_level - b["score"] * 4.0).abs().mean(dim=1).sum().item()
        safety_hit += ((torch.sigmoid(out["safety_logits"]).cpu() >= 0.5) == (b["safety"] >= 0.5)).float().mean(dim=1).sum().item()
    n = max(n, 1)
    return {
        "choice_acc": round(choice_hit / n, 4),
        "noul_brier": round(noul_brier / n, 4),
        "score_mae": round(score_mae / n, 4),
        "safety_acc": round(safety_hit / n, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/local_maze_v1")
    ap.add_argument("--label_dir", default="data/labels")
    ap.add_argument("--weights", default="weights/minimind2-small")
    ap.add_argument("--init", default="out/sft_v2.pt", help="checkpoint with a pretrained backbone/heads")
    ap.add_argument("--out", default="out/heads.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--steps", type=int, default=0, help="0 = full epoch")
    ap.add_argument("--w_choice", type=float, default=1.0)
    ap.add_argument("--w_noul", type=float, default=0.5)
    ap.add_argument("--w_score", type=float, default=0.5)
    ap.add_argument("--w_safety", type=float, default=0.3)
    ap.add_argument("--goal_delta", type=int, default=1, help="1 = feed goal delta to the choice head")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    import random as _random
    _random.seed(args.seed)
    device = torch.device(args.device)
    tok = build_tokenizer(args.weights)
    cfg = build_config(args.weights)
    model = DecisionModel(cfg).to(device)
    info = load_backbone(model, args.weights)
    print(f"[init] backbone loaded={info.get('loaded')}")
    # optionally start from a checkpoint whose backbone was already fine-tuned on mazes
    init_path = Path(args.init)
    if init_path.exists():
        ck = torch.load(init_path, map_location=device, weights_only=False)
        state = {k.replace("backbone.", "", 1): v for k, v in ck["model"].items() if k.startswith("backbone.")}
        missing, unexpected = model.backbone.load_state_dict(state, strict=False)
        print(f"[init] backbone warm-start from {init_path} (missing={len(missing)})")

    train_ds = DecisionDataset(Path(args.data_dir), Path(args.label_dir), "train", tok)
    dev_ds = DecisionDataset(Path(args.data_dir), Path(args.label_dir), "dev", tok)
    test_ds = DecisionDataset(Path(args.data_dir), Path(args.label_dir), "test", tok)
    coll = lambda b: collate(b, tok.pad_token_id)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=coll)
    dev_dl = DataLoader(dev_ds, batch_size=32, shuffle=False, collate_fn=coll)
    test_dl = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=coll)

    opt = torch.optim.AdamW(model.heads.parameters(), lr=args.lr)
    if not args.goal_delta:
        with torch.no_grad():
            model.heads.choice.weight[:, 512:] = 0.0
        model.heads.choice.weight.requires_grad = True

    step = 0
    for epoch in range(args.epochs):
        model.train()
        for b in train_dl:
            ids, mask = b["ids"].to(device), b["mask"].to(device)
            delta = b["delta"].to(device) if args.goal_delta else torch.zeros(b["delta"].size(0), 2, device=device)
            out = model(ids, mask, delta)
            loss_c = F.cross_entropy(out["choice_logits"], b["choice"].to(device))
            loss_n = F.binary_cross_entropy_with_logits(out["noul_logit"], b["noul"].to(device))
            loss_s = F.mse_loss(expected_level(out["score_logits"]), b["score"].to(device) * 4.0)
            loss_l = F.binary_cross_entropy_with_logits(out["safety_logits"], b["safety"].to(device))
            loss = args.w_choice * loss_c + args.w_noul * loss_n + args.w_score * loss_s + args.w_safety * loss_l
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if step % 20 == 0:
                print(f"[train] step={step} loss={loss.item():.4f} choice={loss_c.item():.4f} "
                      f"noul={loss_n.item():.4f} score={loss_s.item():.4f}", flush=True)
            if args.steps and step >= args.steps:
                break
        if args.steps and step >= args.steps:
            break

    metrics = {"dev": evaluate(model, dev_dl, device), "test": evaluate(model, test_dl, device),
               "steps": step, "tag": args.tag, "goal_delta": args.goal_delta}
    print("[eval] " + json.dumps(metrics, ensure_ascii=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "metrics": metrics}, args.out)
    out_json = Path("results/screening") / f"{args.tag}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()


