"""Reference-conditioned Noul and action risk. Calibrate only on calibration split."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from decision.cache4 import OUT
from decision.world4 import World, EncoderTable
from decision.decode4 import load


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.noul = nn.Sequential(nn.Linear(15, 32), nn.Tanh(), nn.Linear(32, 1))
        self.score = nn.Sequential(nn.Linear(21, 32), nn.Tanh(), nn.Linear(32, 1))
        self.register_buffer("temperature", torch.ones(2))

    def forward(self, x, c, calibrated=True):
        # Reference rollouts start with empty memory, conditional on remaining time.
        x = x[:, :, :6]
        common = torch.cat([c[:, :3], x.mean(1), x.amax(1)], 1)
        n = self.noul(common)
        s = self.score(torch.cat([x, common[:, None].expand(-1, 4, -1)], 2)).squeeze(-1)
        if calibrated:
            n = n / self.temperature[0]
            s = s / self.temperature[1]
        return torch.cat([n, s], 1)

    @torch.no_grad()
    def predict(self, x, c, calibrated=True):
        return (
            self(torch.from_numpy(x), torch.from_numpy(c), calibrated).sigmoid().numpy()
        )


def levels(p):
    # Linear interpolation on {0,1,2,3,4}, preserving E[level] = 4 p_bad.
    return np.maximum(0, 1 - np.abs(p[..., None] * 4 - np.arange(5)))


def data(w, budget=120):
    with np.load(OUT / f"{w.split}_{budget}.npz") as f:
        p, b, y = f["p"], f["b"], f["y"]
    assert np.array_equal(p[: w.n], w.start)
    c = np.stack([w.manhattan[p] / 50, b / 120, w.size[p // w.stride] / 50], 1).astype(
        np.float32
    )
    return tuple(map(torch.from_numpy, (w.static[p], c, y)))


def fit(tr, cal, seed):
    assert (tr.split, cal.split) == ("train", "calibration")
    torch.manual_seed(700 + seed)
    model = Heads()
    opt = torch.optim.AdamW(model.parameters(), lr=0.006)
    x, c, y = data(tr)
    for _ in range(50):
        for i in torch.randperm(len(x)).split(256):
            pred = model(x[i], c[i])
            loss = F.binary_cross_entropy_with_logits(
                pred[:, 0], y[i, 0]
            ) + F.binary_cross_entropy_with_logits(pred[:, 1:], y[i, 1:])
            opt.zero_grad()
            loss.backward()
            opt.step()
    x, c, y = data(cal)
    with torch.no_grad():
        logits = model(x, c, False)
        temps = torch.linspace(0.5, 3, 101)
        for i, sl in enumerate([slice(0, 1), slice(1, None)]):
            losses = [
                F.binary_cross_entropy_with_logits(logits[:, sl] / t, y[:, sl])
                for t in temps
            ]
            model.temperature[i] = temps[torch.stack(losses).argmin()]
    print(seed, model.temperature.tolist())
    torch.save(model.state_dict(), OUT / f"s{seed}" / "heads.pt")


def heads(seed):
    net = Heads()
    net.load_state_dict(
        torch.load(OUT / f"s{seed}" / "heads.pt", map_location="cpu", weights_only=True)
    )
    return net.eval()


if __name__ == "__main__":
    torch.set_num_threads(1)
    table = EncoderTable()
    tr, cal = [World(s, table) for s in ("train", "calibration")]
    for s in range(5):
        for w in (tr, cal):
            load(s, "base", table, w)
        fit(tr, cal, s)
