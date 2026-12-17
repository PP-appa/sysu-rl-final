"""Demo from just a 5x5 observation, goal, position and optional visit history."""

import argparse
from contextlib import redirect_stdout
import sys
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file, save_file
from decision.cache4 import OUT, encode
from decision.train4 import Policy
from decision.heads4 import Heads, levels
from decision.maze_env import DELTAS

DEMO = Path("results/v4/demo_seed0.safetensors")


def export():
    root = OUT / "s0"

    def read(name):
        return torch.load(root / f"{name}.pt", weights_only=True, map_location="cpu")

    p = read("probe")
    weights = {"mean": p["mean"], "sd": p["sd"]}
    for name, params in [
        ("probe", p["model"]),
        ("policy", read("base")),
        ("heads", read("heads")),
    ]:
        weights.update({f"{name}.{k}": v for k, v in params.items()})
    save_file(weights, str(DEMO))


class Predictor:
    def __init__(self):
        weights = load_file(str(DEMO))
        self.mean, self.sd = weights["mean"], weights["sd"]
        self.policy = Policy()
        self.heads = Heads()
        self.probe = nn.Sequential(nn.Linear(512, 96), nn.GELU(), nn.Linear(96, 4))
        for name, model in [
            ("policy", self.policy),
            ("heads", self.heads),
            ("probe", self.probe),
        ]:
            model.load_state_dict(
                {
                    k.split(".", 1)[1]: v
                    for k, v in weights.items()
                    if k.startswith(name + ".")
                }
            )
            model.eval()

    @torch.no_grad()
    def predict(
        self,
        window,
        size,
        position,
        goal,
        remaining=120,
        visits=None,
        previous=None,
        embedding=None,
    ):
        if (
            len(window) != 5
            or any(len(row) != 5 or not set(row) <= set(".AX#") for row in window)
            or window[2][2] != "A"
        ):
            raise ValueError("Expected 5x5 ASCII with A at center")
        if remaining <= 0 or tuple(position) == tuple(goal):
            raise ValueError("Terminal observation")
        if embedding is None:
            # Match encoder batch shape to avoid BF16 kernel variation on CUDA.
            device = "cuda" if torch.cuda.is_available() else "cpu"
            with redirect_stdout(sys.stderr):
                embedding = encode(
                    ["\n".join(window)] * (256 if device == "cuda" else 1), device
                )[0][0]
        z = ((torch.as_tensor(embedding) - self.mean) / self.sd).clamp(-6, 6)
        legal = self.probe(z)
        visits = visits or {}
        dr, dc = goal[0] - position[0], goal[1] - position[1]
        md = abs(dr) + abs(dc)
        features = []
        for i, (a, b) in enumerate(DELTAS):
            near = position[0] + a, position[1] + b
            exits = sum(window[2 + a + u][2 + b + v] in ".A" for u, v in DELTAS) - 1
            along = dr * a + dc * b
            count = visits.get(near, 0)
            features.append(
                [
                    float(legal[i].clamp(-8, 8)) / 8,
                    1 if along > 0 else -1,
                    along / (md + 1),
                    near == tuple(goal),
                    exits == 0,
                    exits / 3,
                    count > 0,
                    min(count, 5) / 5,
                    near == previous,
                ]
            )
        x = torch.tensor([features], dtype=torch.float32)
        c = torch.tensor(
            [
                [
                    md / 50,
                    remaining / 120,
                    size / 50,
                    min(visits.get(tuple(position), 0), 5) / 5,
                ]
            ]
        )
        choice = self.policy.logits(x).softmax(1)[0]
        aux = self.heads(x, c).sigmoid()[0].numpy()
        return dict(
            order=["east", "north", "south", "west"],
            Choice=choice.tolist(),
            Noul=float(aux[0]),
            Score=(4 * aux[1:]).tolist(),
            level_probs=levels(aux[1:]).tolist(),
            legal=legal.sigmoid().tolist(),
            action="ENSW"[int(choice.argmax())],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    parser.add_argument(
        "--split", choices=["train", "dev", "test", "ood"], default="test"
    )
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if args.export:
        export()
    else:
        from decision.cache4 import records

        torch.set_num_threads(1)
        _, e = list(records(args.split))[args.index]
        print(
            json.dumps(
                Predictor().predict(e.render_window(), e.size, e.position, e.goal),
                indent=2,
            )
        )
