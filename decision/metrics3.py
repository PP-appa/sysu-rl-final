"""Metrics for the three reported heads: accuracy, Brier, ECE and AUC."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision.model import DecisionModel, build_config, load_backbone  # noqa: E402
from decision.train3 import DecisionDataset, build_tokenizer, collate, expected_level  # noqa: E402


def ece(prob, target, bins=10):
    prob = np.asarray(prob).ravel()
    target = np.asarray(target).ravel()
    edges = np.linspace(0, 1, bins + 1)
    total = len(prob)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & (prob < hi)
        if m.sum() == 0:
            continue
        err += abs(prob[m].mean() - target[m].mean()) * m.sum() / total
    return float(err)


def auc(score, label):
    score = np.asarray(score).ravel()
    label = np.asarray(label).ravel().astype(int)
    if label.min() == label.max():
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    pos, neg = label.sum(), len(label) - label.sum()
    return float((ranks[label == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


@torch.no_grad()
def collect(model, loader, device):
    noul_p, noul_t, score_p, score_t, choice_hit, safety_hit, n = [], [], [], [], 0, 0.0, 0
    for b in loader:
        out = model(b["ids"].to(device), b["mask"].to(device), b["delta"].to(device))
        bs = b["ids"].size(0)
        n += bs
        choice_hit += (out["choice_logits"].argmax(-1).cpu() == b["choice"]).sum().item()
        safety_hit += ((torch.sigmoid(out["safety_logits"]).cpu() >= 0.5) == (b["safety"] >= 0.5)).float().mean(dim=1).sum().item()
        noul_p.append(torch.sigmoid(out["noul_logit"]).cpu().numpy())
        noul_t.append(b["noul"].numpy())
        sp = expected_level(out["score_logits"]).cpu().numpy()
        score_p.append(sp.reshape(-1))
        score_t.append((b["score"] * 4.0).numpy().reshape(-1))
    return {
        "choice_acc": choice_hit / max(n, 1),
        "safety_acc": safety_hit / max(n, 1),
        "noul": np.concatenate(noul_p), "noul_t": np.concatenate(noul_t),
        "score": np.concatenate(score_p), "score_t": np.concatenate(score_t),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/heads_ppo.pt")
    ap.add_argument("--data_dir", default="data/local_maze_v1")
    ap.add_argument("--label_dir", default="data/labels")
    ap.add_argument("--weights", default="weights/minimind2-small")
    ap.add_argument("--json_out", default="results/final/heads_metrics.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    tok = build_tokenizer(args.weights)
    cfg = build_config(args.weights)
    model = DecisionModel(cfg).to(device)
    load_backbone(model, args.weights)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=False)["model"])
    model.eval()

    report = {}
    for split in ("train", "dev", "test", "ood"):
        ds = DecisionDataset(Path(args.data_dir), Path(args.label_dir), split, tok)
        dl = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=lambda b: collate(b, tok.pad_token_id))
        c = collect(model, dl, device)
        report[split] = {
            "choice_acc": round(c["choice_acc"], 4),
            "safety_acc": round(c["safety_acc"], 4),
            "noul_brier": round(float(((c["noul"] - c["noul_t"]) ** 2).mean()), 4),
            "noul_ece": round(ece(c["noul"], c["noul_t"]), 4),
            "noul_auc": round(auc(c["noul"], c["noul_t"] > 0.5), 4),
            "score_brier": round(float(((c["score"] / 4.0 - c["score_t"] / 4.0) ** 2).mean()), 4),
            "score_ece": round(ece(c["score"] / 4.0, c["score_t"] / 4.0), 4),
            "score_auc": round(auc(c["score"], c["score_t"] >= 2), 4),
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
