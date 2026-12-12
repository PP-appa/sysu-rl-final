"""NanoJev Maze subset -> (state text, four passability labels).

Each JSONL row holds one maze state rendered as a 5x5 ASCII window plus four
boolean questions in ``questions`` and their answers in ``gold``.  We keep one
example per state: the network reads the window once and predicts four logits.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

DIRECTIONS = ("clear_east", "clear_north", "clear_south", "clear_west")

# 24 cells of the 5x5 window around the agent (centre excluded), row-major order.
WINDOW_OFFSETS = [
    (dr, dc)
    for dr in range(-2, 3)
    for dc in range(-2, 3)
    if not (dr == 0 and dc == 0)
]


def window_labels(env_state: dict) -> list[float]:
    """Occupancy of the 24 window cells: 1 = inside the maze and traversable."""
    size = int(env_state["size"])
    walls = {tuple(w) for w in env_state["walls"]}
    ar, ac = env_state["position"]
    labels = []
    for dr, dc in WINDOW_OFFSETS:
        r, c = ar + dr, ac + dc
        inside = 0 <= r < size and 0 <= c < size
        labels.append(1.0 if inside and (r, c) not in walls else 0.0)
    return labels


def load_rows(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def to_example(row: dict) -> dict:
    gold = row["gold"]
    labels = [1.0 if gold[d] else 0.0 for d in DIRECTIONS]
    return {
        "id": row["id"],
        "text": row["state"],
        "labels": labels,
        "window": window_labels(row["metadata"]["environment_state"]),
        "env_state": row["metadata"]["environment_state"],
    }


class MazeStateDataset(Dataset):
    def __init__(self, path: str | Path, tokenizer, max_length: int = 256):
        self.rows = [to_example(r) for r in load_rows(path)]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        ex = self.rows[idx]
        enc = self.tokenizer(
            ex["text"],
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )
        return {
            "input_ids": enc["input_ids"],
            "labels": ex["labels"],
            "window": ex["window"],
            "length": len(enc["input_ids"]),
        }


def collate(batch: list[dict], pad_id: int) -> dict:
    max_len = max(b["length"] for b in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, b in enumerate(batch):
        ids = torch.tensor(b["input_ids"], dtype=torch.long)
        input_ids[i, : len(ids)] = ids
        mask[i, : len(ids)] = 1
    labels = torch.tensor([b["labels"] for b in batch], dtype=torch.float32)
    window = torch.tensor([b["window"] for b in batch], dtype=torch.float32)
    return {"input_ids": input_ids, "attention_mask": mask, "labels": labels, "window": window}
