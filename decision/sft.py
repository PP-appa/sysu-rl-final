"""Supervised fine-tuning of the decision heads on the NanoJev Maze subset.

Loss: binary cross-entropy on the four passability questions (the "Noul" head) plus a
small auxiliary cross-entropy on the ordered risk level (the "Score" head), whose
target is the fraction of blocked neighbours of the current cell.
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
from decision.data import DIRECTIONS, MazeStateDataset, collate  # noqa: E402
from decision.model import DecisionModel, build_config, load_backbone  # noqa: E402


def build_tokenizer(weights_dir: str | Path) -> PreTrainedTokenizerFast:
    path = Path(weights_dir) / "tokenizer.json"
    if not path.exists():
        raise FileNotFoundError(f"tokenizer.json not found under {weights_dir}")
    # The three special tokens already exist in the vocab (ids 0/1/2); declaring them
    # here only wires up pad/eos/bos without growing the embedding table.
    return PreTrainedTokenizerFast(
        tokenizer_file=str(path),
        pad_token="<|endoftext|>",
        eos_token="<|im_end|>",
        bos_token="<|im_start|>",
        unk_token="<|endoftext|>",
    )


def risk_targets(labels: torch.Tensor, n_levels: int = 5) -> torch.Tensor:
    blocked = 1.0 - labels.mean(dim=-1)
    return torch.round(blocked * (n_levels - 1)).long()


def evaluate(model, loader, device) -> dict:
    model.eval()
    correct = total = 0
    cell_correct = cell_total = 0
    per_dir = [0] * len(DIRECTIONS)
    per_dir_total = [0] * len(DIRECTIONS)
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            window = batch["window"].to(device)
            out = model(ids, mask)
            pred = (torch.sigmoid(out["safety_logits"]) >= 0.5).float()
            correct += (pred == labels).sum().item()
            total += labels.numel()
            for i in range(len(DIRECTIONS)):
                per_dir[i] += (pred[:, i] == labels[:, i]).sum().item()
                per_dir_total[i] += labels.size(0)
            cell_pred = (torch.sigmoid(out["cell_logits"]) >= 0.5).float()
            cell_correct += (cell_pred == window).sum().item()
            cell_total += window.numel()
    return {
        "accuracy": correct / max(total, 1),
        "cell_accuracy": cell_correct / max(cell_total, 1),
        "per_direction": {d: per_dir[i] / max(per_dir_total[i], 1) for i, d in enumerate(DIRECTIONS)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/local_maze_v1")
    ap.add_argument("--weights", default="weights/minimind2-small")
    ap.add_argument("--out", default="out/decision_sft.pt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--max_steps", type=int, default=0, help="0 = full epoch")
    ap.add_argument("--unfreeze_backbone", action="store_true",
                    help="fine-tune the 26M backbone instead of training only the heads")
    ap.add_argument("--backbone_lr", type=float, default=1e-5)
    ap.add_argument("--cell_weight", type=float, default=0.5, help="weight of the 24-cell occupancy loss")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tokenizer = build_tokenizer(args.weights)
    device = torch.device(args.device)

    config = build_config(args.weights)
    model = DecisionModel(config).to(device)
    info = load_backbone(model, args.weights)
    print(f"[init] backbone loaded={info.get('loaded')} missing={info.get('missing')} unexpected={info.get('unexpected')}")

    train_ds = MazeStateDataset(Path(args.data_dir) / "train.jsonl", tokenizer, args.max_length)
    test_ds = MazeStateDataset(Path(args.data_dir) / "test.jsonl", tokenizer, args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=lambda b: collate(b, tokenizer.pad_token_id))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=lambda b: collate(b, tokenizer.pad_token_id))
    print(f"[data] train={len(train_ds)} test={len(test_ds)}")

    if args.unfreeze_backbone:
        opt = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": args.backbone_lr},
            {"params": model.heads.parameters(), "lr": args.lr},
        ])
        print(f"[init] backbone unfrozen (lr={args.backbone_lr})")
    else:
        for p in model.backbone.parameters():
            p.requires_grad = False
        opt = torch.optim.AdamW(model.heads.parameters(), lr=args.lr)

    step = 0
    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            window = batch["window"].to(device)
            out = model(ids, mask)
            bce = F.binary_cross_entropy_with_logits(out["safety_logits"], labels)
            aux = F.cross_entropy(out["score_logits"], risk_targets(labels))
            cell = F.binary_cross_entropy_with_logits(out["cell_logits"], window)
            loss = bce + 0.2 * aux + args.cell_weight * cell
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % 10 == 0:
                acc = ((torch.sigmoid(out["safety_logits"]) >= 0.5).float() == labels).float().mean().item()
                cell_acc = ((torch.sigmoid(out["cell_logits"]) >= 0.5).float() == window).float().mean().item()
                print(f"[train] epoch={epoch} step={step} loss={loss.item():.4f} bce={bce.item():.4f} "
                      f"cell={cell.item():.4f} acc={acc:.3f} cell_acc={cell_acc:.3f}")
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break

    metrics = {}
    for split in ("train", "dev", "test", "ood"):
        ds = MazeStateDataset(Path(args.data_dir) / f"{split}.jsonl", tokenizer, args.max_length)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=lambda b: collate(b, tokenizer.pad_token_id))
        metrics[split] = evaluate(model, loader, device)
    print("[eval] " + json.dumps(metrics, ensure_ascii=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config.to_dict(),
                "metrics": metrics, "step": step}, args.out)
    print(f"[save] {args.out}")


if __name__ == "__main__":
    main()
