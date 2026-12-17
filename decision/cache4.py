"""Frozen MiniMind feature table. Keys contain only the current ASCII window."""

import hashlib
import json
from pathlib import Path

import numpy as np
from decision.maze_env import MazeEnv

DATA = Path("data/local_maze_v1")
WEIGHTS = Path("weights/minimind2-small")
OUT = Path("out/v4")
SPLITS = ("train", "dev", "calibration", "test", "ood")


def records(split):
    with (DATA / f"{split}.jsonl").open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            yield row, MazeEnv.from_state(row["metadata"]["environment_state"])


def key(env):
    return "\n".join(env.render_window())


def windows(split):
    seen = set()
    for _, env in records(split):
        for r in range(env.size):
            for c in range(env.size):
                if env.is_free((r, c)):
                    env.position = (r, c)
                    seen.add(key(env))
    return sorted(seen)


def encode(keys, device, random_init=False):
    import torch
    from decision.model import DecisionModel, build_config, load_backbone
    from decision.train3 import build_tokenizer

    torch.manual_seed(42)
    model = DecisionModel(build_config(WEIGHTS))
    info = load_backbone(model, WEIGHTS)
    if random_init:
        # Match the released architecture, including absent Q/K normalization.
        torch.manual_seed(42)
        model = DecisionModel(build_config(WEIGHTS))
        for layer in model.backbone.model.layers:
            layer.self_attn.q_norm = torch.nn.Identity()
            layer.self_attn.k_norm = torch.nn.Identity()
    print(info, flush=True)
    if not info["loaded"] or info["unexpected"] or info["missing"] != 17:
        raise RuntimeError("Expected MiniMind2-small with tied head and no QK norms")
    tok = build_tokenizer(WEIGHTS)
    model.eval().requires_grad_(False).to(device)
    # Fixed-length character encoding avoids BPE merging adjacent cells.
    chars = {ch: tok.encode(ch, add_special_tokens=False) for ch in ".#AX\n"}
    assert all(len(v) == 1 for v in chars.values()), chars
    prefix = tok.encode("Local map:\n", add_special_tokens=False)
    ids = torch.tensor([prefix + [chars[ch][0] for ch in k] for k in keys])
    vectors, local = [], []
    cell = [len(prefix) + i for i in (15, 8, 20, 13)]  # 5 ASCII cells + newline per row
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=device == "cuda"
    ):
        for batch in ids.split(256 if device == "cuda" else 32):
            h = model.backbone.model(batch.to(device))[0]
            vectors.append(h[:, -1].float().cpu())
            local.append(h[:, cell, :128].flatten(1).float().cpu())
    return torch.cat(vectors).numpy(), torch.cat(local).numpy()


def main():
    import torch

    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    # No fitted statistics, labels, coordinates, goals or split identifiers enter the encoder.
    keys = sorted(set().union(*(windows(s) for s in SPLITS)))
    print(len(keys), "distinct windows", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, local = encode(keys, device)
    rand, rand_local = encode(keys, device, True)
    for name, z in [("local", local), ("random", rand), ("random_local", rand_local)]:
        assert np.isfinite(z).all()
        np.savez(OUT / f"{name}.npz", keys=keys, x=z)
    assert np.isfinite(x).all()
    np.savez(OUT / "features.npz", keys=keys, x=x)
    print(x.shape, hashlib.sha256(x.tobytes()).hexdigest())


if __name__ == "__main__":
    main()
