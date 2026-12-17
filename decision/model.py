"""MiniMind backbone adapted into a decision model.

The LLM is used without generation: one forward pass turns the 5x5 map text into a
pooled hidden state, and three small heads read that state:

* ``safety``  four logits -> P(the cell east/north/south/west is free)   (Noul)
* ``score``   five logits -> risk level of the current situation        (Score)
* ``value``   one logit   -> expected return, used by PPO's critic      (Critic)

Choice is composed downstream: ``policy.choice_probs`` turns the safety logits into a
distribution over legal candidate moves.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "minimind"))
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402


class DecisionHeads(nn.Module):
    def __init__(self, hidden_size: int, n_dirs: int = 4, n_levels: int = 5):
        super().__init__()
        # auxiliary legality head (supervised by the public 4-boolean labels)
        self.safety = nn.Linear(hidden_size, n_dirs)
        # the three reported outputs
        self.choice = nn.Linear(hidden_size + 7, n_dirs)   # + goal delta / remaining / visit counts
        self.noul = nn.Linear(hidden_size, 1)              # P(task success)
        self.score = nn.Linear(hidden_size, n_dirs * n_levels)  # per-action risk levels

    def forward(self, pooled: torch.Tensor, goal_delta: torch.Tensor) -> dict[str, torch.Tensor]:
        gd = goal_delta.to(pooled.dtype)
        out = {
            "safety_logits": self.safety(pooled),
            "choice_logits": self.choice(torch.cat([pooled, gd], dim=-1)),
            "noul_logit": self.noul(pooled).squeeze(-1),
            "score_logits": self.score(pooled).view(pooled.size(0), 4, 5),
        }
        return out


class DecisionModel(nn.Module):
    """Backbone + heads. ``pooled`` is the last non-pad token's hidden state."""

    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.backbone = MiniMindForCausalLM(config)
        self.heads = DecisionHeads(config.hidden_size)

    def encode(self, input_ids, attention_mask) -> torch.Tensor:
        # MiniMindModel.forward already applies the final RMSNorm before returning,
        # so we do NOT normalise a second time here.
        hidden = self.backbone.model(input_ids, attention_mask=attention_mask)[0]
        last = attention_mask.sum(dim=1).clamp(min=1) - 1
        pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
        return pooled

    def forward(self, input_ids, attention_mask, goal_delta=None) -> dict[str, torch.Tensor]:
        pooled = self.encode(input_ids, attention_mask)
        if goal_delta is None:
            goal_delta = pooled.new_zeros((pooled.size(0), self.heads.choice.in_features - pooled.size(-1)))
        out = self.heads(pooled, goal_delta)
        out["pooled"] = pooled
        return out


def build_config(weights_dir: str | Path) -> MiniMindConfig:
    """Read HF ``config.json`` when present, else the 26M defaults."""
    cfg_path = Path(weights_dir) / "config.json"
    if cfg_path.exists():
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return MiniMindConfig(**{k: v for k, v in raw.items() if not k.startswith("_")})
    return MiniMindConfig(hidden_size=512, num_hidden_layers=8)


def load_backbone(model: DecisionModel, weights_dir: str | Path) -> dict:
    """Load MiniMind weights into the backbone; heads stay randomly initialised.

    The released 26M checkpoint predates the QK-norm update in the upstream code, so its
    state dict has no ``q_norm``/``k_norm`` weights.  Loading with strict=False would leave
    those two RMSNorms randomly initialised and silently corrupt attention, so we swap
    them for ``nn.Identity`` when they are missing from the checkpoint.
    """
    path = Path(weights_dir) / "model.safetensors"
    if not path.exists():
        return {"loaded": False, "reason": f"{path} not found"}
    state = load_file(str(path))
    state = {k: v for k, v in state.items() if not k.startswith("lm_head")}
    missing, unexpected = model.backbone.load_state_dict(state, strict=False)
    no_qk_norm = any("q_norm" in k for k in missing)
    if no_qk_norm:
        for layer in model.backbone.model.layers:
            layer.self_attn.q_norm = nn.Identity()
            layer.self_attn.k_norm = nn.Identity()
    return {"loaded": True, "missing": len(missing), "unexpected": len(unexpected),
            "qk_norm": "identity" if no_qk_norm else "loaded"}


def safety_probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits)


def choice_probs(safety_logits: torch.Tensor, legal_only: bool = True) -> torch.Tensor:
    """Choice over the four candidate moves; blocked directions are masked out."""
    probs = torch.softmax(safety_logits, dim=-1)
    if legal_only:
        mask = (torch.sigmoid(safety_logits) >= 0.5).float()
        mask = torch.where(mask.sum(dim=-1, keepdim=True) > 0, mask, torch.ones_like(mask))
        probs = probs * mask
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return probs


def score_value(logits: torch.Tensor) -> torch.Tensor:
    """Expected risk level in [0, n_scores-1] from the ordered score head."""
    p = torch.softmax(logits, dim=-1)
    levels = torch.arange(p.size(-1), device=p.device, dtype=p.dtype)
    return (p * levels).sum(dim=-1)


__all__ = [
    "DecisionModel",
    "DecisionHeads",
    "build_config",
    "load_backbone",
    "safety_probs",
    "choice_probs",
    "score_value",
    "F",
]

