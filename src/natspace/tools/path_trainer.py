# SPDX-License-Identifier: Apache-2.0
"""Parallel Stage-1 `0`-Vocab BERT training & strict Out-of-Fold (OOF) `NatGate` restoration trainer."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file as save_safetensors
from torch import nn

from natspace.contracts.config import PathPipeSpec
from natspace.math import compute_auroc
from natspace.tools.traces import TraceShard


class _WindowedBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Sequential(nn.Linear(d, d, bias=False), nn.Dropout(dropout))
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        bsz, t_len, d = x.shape
        hd = d // self.n_heads
        q, k, v = self.qkv(self.ln1(x)).view(bsz, t_len, 3, self.n_heads, hd).permute(2, 0, 3, 1, 4)
        sc = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        diag = torch.eye(t_len, dtype=torch.bool, device=x.device)[None, None, :, :]
        comb = (attn_mask[None, None, :, :] | (~valid_mask[:, None, None, :])) & (~diag)
        w = torch.softmax(sc.masked_fill(comb, -1e9), dim=-1)
        vm = valid_mask.unsqueeze(-1).float()
        x = (x + self.proj((w @ v).transpose(1, 2).reshape(bsz, t_len, d))) * vm
        return (x + self.ffn(self.ln2(x))) * vm


class ZeroVocabPipeEncoder(nn.Module):
    """2-layer `0`-vocab bidirectional window encoder for one Stage-1 `NatPath` pipe."""

    def __init__(self, c_in: int, window_tokens: int, d_model: int = 32, n_heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.window_tokens = window_tokens
        self.d_model = d_model
        self.proj = nn.Sequential(nn.Linear(c_in, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.b1 = _WindowedBlock(d_model, n_heads, dropout)
        self.b2 = _WindowedBlock(d_model, n_heads, dropout)
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Linear(2 * d_model, 1)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        t_len = x.shape[1]
        idx = torch.arange(t_len, device=x.device)
        hw = t_len if self.window_tokens <= 0 else max(1, self.window_tokens // 2)
        amask = (idx[None, :] - idx[:, None]).abs() > hw
        pad = ~valid_mask
        h = self.b2(self.b1(self.proj(x), amask, valid_mask), amask, valid_mask)
        w = torch.softmax(self.attn_pool(h).squeeze(-1).masked_fill(pad, -1e9), dim=-1).unsqueeze(-1)
        ap = (h * w).sum(dim=1)
        mp = h.masked_fill(pad.unsqueeze(-1), -1e9).max(dim=1).values
        return self.head(torch.cat([ap, mp], dim=-1)).squeeze(-1)


def _select_pipe_tensor(shard: TraceShard, pipe: PathPipeSpec) -> np.ndarray:
    mapping = {
        "prism": shard.prism_channels,
        "scope_horizontal": shard.horiz_channels,
        "scope_vertical": shard.vert_channels,
    }
    if pipe.source == "scope_joint":
        if shard.horiz_channels is None or shard.vert_channels is None:
            raise ValueError(f"Pipe '{pipe.id}' requires both horiz_channels and vert_channels")
        raw = np.concatenate([shard.vert_channels, shard.horiz_channels], axis=-1)
    else:
        raw = mapping[pipe.source]
        if raw is None:
            raise ValueError(f"Shard '{shard.split_name}' is missing source '{pipe.source}' for pipe '{pipe.id}'")
    c_tot = raw.shape[-1]
    c0 = int(math.floor(pipe.layer_start * c_tot))
    c1 = max(c0 + 1, int(math.ceil(pipe.layer_end * c_tot)))
    return raw[:, :, c0:c1]


def _make_stratified_folds(labels: np.ndarray, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    i0, i1 = np.where(labels == 0)[0], np.where(labels == 1)[0]
    if len(i0) < n_folds or len(i1) < n_folds:
        raise ValueError(f"Need at least {n_folds} samples per class for {n_folds}-fold OOF training")
    rng.shuffle(i0)
    rng.shuffle(i1)
    s0, s1 = np.array_split(i0, n_folds), np.array_split(i1, n_folds)
    return [
        (np.concatenate([np.concatenate([s0[j], s1[j]]) for j in range(n_folds) if j != k]), np.concatenate([s0[k], s1[k]]))
        for k in range(n_folds)
    ]


def _fit_restoration_weights(oof_mat: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, float]:
    xt = torch.tensor(oof_mat, dtype=torch.float32)
    yt = torch.tensor(labels, dtype=torch.float32)
    w = torch.zeros(oof_mat.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(250):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(xt @ w + b, yt) + 0.03 * (w * w).sum()
        loss.backward()
        opt.step()
    return w.detach().numpy(), float(b.detach().item())


@dataclass(frozen=True)
class TrainedPathBundleReceipt:
    """Training receipt for a `safetensors`-exported parallel `NatPath` + `NatGate` OOF bundle."""

    bundle_dir: str
    pipe_oof_aurocs: dict[str, float]
    restoration_gate_oof_auroc: float


def train_parallel_path_bundle(
    shard: TraceShard,
    pipes: tuple[PathPipeSpec, ...],
    out_dir: Path,
    *,
    n_folds: int = 3,
    epochs: int = 12,
    d_model: int = 24,
    seed: int = 42,
    device: str = "cpu",
) -> TrainedPathBundleReceipt:
    """Train parallel Stage-1 `0`-vocab BERT pipes with strict OOF splits + thin L2 restoration gate."""
    active_pipes = [p for p in pipes if p.enabled]
    if not active_pipes:
        raise ValueError("At least one enabled PathPipeSpec is required")
    folds = _make_stratified_folds(shard.labels, n_folds=n_folds, seed=seed)
    dev = torch.device(device)

    tensors_to_save: dict[str, torch.Tensor] = {}
    oof_cols: list[np.ndarray] = []
    pipe_aurocs: dict[str, float] = {}

    for p_idx, pipe in enumerate(active_pipes):
        x_raw = _select_pipe_tensor(shard, pipe)
        t_max = x_raw.shape[1]
        oof = np.zeros(len(shard.labels), dtype=np.float32)
        for f_idx, (tr, va) in enumerate(folds):
            cat = np.concatenate([x_raw[i, : max(1, int(shard.lengths[i]))] for i in tr], axis=0)
            mu, sd = cat.mean(0, keepdims=True), np.maximum(cat.std(0, keepdims=True), 1e-4)
            xtr = np.clip((x_raw[tr] - mu[:, None, :]) / sd[:, None, :], -10, 10).astype(np.float32)
            xva = np.clip((x_raw[va] - mu[:, None, :]) / sd[:, None, :], -10, 10).astype(np.float32)
            mtr = np.arange(t_max)[None, :] < shard.lengths[tr, None]
            mva = np.arange(t_max)[None, :] < shard.lengths[va, None]

            torch.manual_seed(seed + p_idx * 31 + f_idx)
            mdl = ZeroVocabPipeEncoder(x_raw.shape[-1], pipe.window_tokens, d_model=d_model).to(dev)
            opt = torch.optim.AdamW(mdl.parameters(), lr=2e-3, weight_decay=0.02)
            yt = torch.tensor(shard.labels[tr], dtype=torch.float32, device=dev)
            mt_t, xt_t = torch.tensor(mtr, device=dev), torch.tensor(xtr, device=dev)
            for _ in range(epochs):
                mdl.train()
                opt.zero_grad()
                nn.functional.binary_cross_entropy_with_logits(mdl(xt_t, mt_t), yt).backward()
                opt.step()

            mdl.eval()
            with torch.no_grad():
                pv = torch.sigmoid(mdl(torch.tensor(xva, device=dev), torch.tensor(mva, device=dev))).cpu().numpy()
            oof[va] = pv
            for k, v in mdl.state_dict().items():
                tensors_to_save[f"{pipe.id}.fold{f_idx}.{k}"] = v.detach().cpu().contiguous()
            tensors_to_save[f"{pipe.id}.fold{f_idx}._mean"] = torch.from_numpy(mu.astype(np.float32)).contiguous()
            tensors_to_save[f"{pipe.id}.fold{f_idx}._std"] = torch.from_numpy(sd.astype(np.float32)).contiguous()

        oof_cols.append(oof)
        pipe_aurocs[pipe.id] = round(compute_auroc(oof[shard.labels == 1], oof[shard.labels == 0]), 4)

    oof_mat = np.column_stack(oof_cols)
    gw, gb = _fit_restoration_weights(oof_mat, shard.labels)
    gate_oof = 1.0 / (1.0 + np.exp(-(oof_mat @ gw + gb)))
    gate_auc = round(compute_auroc(gate_oof[shard.labels == 1], gate_oof[shard.labels == 0]), 4)
    tensors_to_save["restoration_gate.weights"] = torch.from_numpy(gw.astype(np.float32)).contiguous()
    tensors_to_save["restoration_gate.bias"] = torch.tensor([gb], dtype=torch.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors(tensors_to_save, str(out_dir / "natpath_bundle.safetensors"))
    meta = {
        "n_folds": n_folds,
        "d_model": d_model,
        "pipes": [{"id": p.id, "source": p.source, "window_tokens": p.window_tokens, "oof_auroc": pipe_aurocs[p.id]} for p in active_pipes],
        "restoration_gate_oof_auroc": gate_auc,
    }
    (out_dir / "natpath_bundle.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return TrainedPathBundleReceipt(bundle_dir=str(out_dir), pipe_oof_aurocs=pipe_aurocs, restoration_gate_oof_auroc=gate_auc)
