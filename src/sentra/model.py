from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .teacher import load_teacher_artifact


TRAINED_MODEL_ARTIFACT_TYPE = "sentra_trained_model_artifact_v1"


class TCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        padding = (k - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=k, dilation=dilation, padding=padding)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=k, dilation=dilation, padding=padding)
        self.dropout = nn.Dropout(dropout)
        self.down = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(x)[..., : x.shape[-1]]
        y = F.gelu(y)
        y = self.dropout(y)
        y = self.conv2(y)[..., : x.shape[-1]]
        y = F.gelu(y)
        y = self.dropout(y)
        return y + self.down(x)


class GroupSpecificStem(nn.Module):
    def __init__(self, group_names: List[str], stem_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.group_names = list(group_names)
        self.stems = nn.ModuleDict(
            {
                g: nn.Sequential(
                    nn.Conv1d(1, stem_dim, kernel_size=5, stride=2, padding=2),
                    nn.GELU(),
                    nn.Conv1d(stem_dim, stem_dim, kernel_size=3, stride=1, padding=1),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for g in self.group_names
            }
        )

    def forward_one(self, x: torch.Tensor, group_name: str) -> torch.Tensor:
        return self.stems[group_name](x)

    def forward(self, x_by_group: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {g: self.forward_one(x, g) for g, x in x_by_group.items()}


class SharedTCN(nn.Module):
    def __init__(self, in_ch: int, hidden: int, out_ch: int, levels: int, dropout: float = 0.1):
        super().__init__()
        layers = []
        ch = in_ch
        for i in range(levels):
            layers.append(TCNBlock(ch, hidden, k=3, dilation=2**i, dropout=dropout))
            ch = hidden
        self.tcn = nn.Sequential(*layers)
        self.out_proj = nn.Conv1d(hidden, out_ch, kernel_size=1) if hidden != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.tcn(x))


class WindowPooling(nn.Module):
    def forward(self, u: torch.Tensor) -> torch.Tensor:
        mean = u.mean(dim=-1)
        std = u.std(dim=-1, unbiased=False)
        return torch.cat([mean, std], dim=-1)


class TeacherProjector(nn.Module):
    def __init__(self, group_names: List[str], in_dim: int, out_dim: int, freeze: bool = True):
        super().__init__()
        self.group_names = list(group_names)
        self.out_dim = int(out_dim)

        self.heads = nn.ModuleDict(
            {
                g: nn.Sequential(
                    nn.LayerNorm(in_dim, elementwise_affine=False),
                    nn.Linear(in_dim, out_dim, bias=False),
                )
                for g in self.group_names
            }
        )

        for head in self.heads.values():
            nn.init.xavier_uniform_(head[1].weight)

        if freeze:
            for p in self.parameters():
                p.requires_grad = False

    def forward(self, h: torch.Tensor, ch2g: torch.Tensor) -> torch.Tensor:
        bsz, num_channels, _ = h.shape
        out = h.new_zeros((bsz, num_channels, self.out_dim))
        h_in = h.detach()

        for g_idx, g_name in enumerate(self.group_names):
            idx = (ch2g == g_idx).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            out[:, idx, :] = self.heads[g_name](h_in[:, idx, :])

        return out.detach()


class TokenProjection(nn.Module):
    def __init__(
        self,
        in_dim: int,
        token_dim: int,
        n_groups: int,
        n_channels: int,
        id_bias_scale: float = 0.10,
    ):
        super().__init__()
        self.content_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, token_dim),
        )
        self.group_embed = nn.Embedding(n_groups, token_dim)
        self.channel_embed = nn.Embedding(n_channels, token_dim)
        self.mask_content = nn.Embedding(n_channels, token_dim)
        self.id_bias_scale = float(id_bias_scale)

    def forward(self, h: torch.Tensor, ch2g: torch.Tensor) -> torch.Tensor:
        del ch2g
        return self.content_proj(h)

    def apply_mask(self, content_tokens: torch.Tensor, mask_ch: torch.Tensor) -> torch.Tensor:
        mask_ch = mask_ch.long()
        masked = content_tokens.clone()
        batch_idx = torch.arange(content_tokens.shape[0], device=content_tokens.device)
        masked[batch_idx, mask_ch] = self.mask_content(mask_ch)
        return masked

    def make_mask_query(self, mask_ch: torch.Tensor) -> torch.Tensor:
        return self.mask_content(mask_ch.long()).unsqueeze(1)

    def make_value_tokens(
        self,
        content_tokens: torch.Tensor,
        ch2g: torch.Tensor,
        channel_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, num_channels, _ = content_tokens.shape

        if channel_ids is None:
            ch_ids = torch.arange(num_channels, device=content_tokens.device, dtype=torch.long)
        else:
            ch_ids = channel_ids.long().to(content_tokens.device)
            if ch_ids.ndim != 1 or ch_ids.numel() != num_channels:
                raise ValueError(
                    f"channel_ids must have shape [{num_channels}], got {tuple(ch_ids.shape)}"
                )

        g = self.group_embed(ch2g.long())
        c = self.channel_embed(ch_ids)
        id_bias = self.id_bias_scale * (g + c)
        id_bias = id_bias.unsqueeze(0).expand(bsz, -1, -1)

        return content_tokens + id_bias


class InteractionOnlyGlobalGraphBlock(nn.Module):

    def __init__(self, d: int, num_heads: int = 1, dropout: float = 0.1):
        super().__init__()
        assert d % num_heads == 0
        self.attn = nn.MultiheadAttention(
            embed_dim=d,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d)

    def forward(
        self,
        q_tokens: torch.Tensor,
        k_tokens: torch.Tensor,
        v_tokens: torch.Tensor,
        return_attention: bool = False,
        diagonal_mask: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, num_query, _ = q_tokens.shape
        del bsz

        num_key = k_tokens.shape[1]
        attn_mask = None
        if diagonal_mask:
            if num_query != num_key:
                raise ValueError(
                    "diagonal_mask=True requires q_tokens and k_tokens to have the same number of tokens."
                )
            attn_mask = torch.eye(num_query, num_key, device=q_tokens.device, dtype=torch.bool)

        y, attn = self.attn(
            q_tokens,
            k_tokens,
            v_tokens,
            attn_mask=attn_mask,
            need_weights=return_attention,
            average_attn_weights=True,
        )

        x = self.norm1(q_tokens + y)
        z = self.ff(x)
        x = self.norm2(x + z)

        if return_attention and attn is not None and diagonal_mask and num_query == num_key:
            eye = torch.eye(num_query, num_key, device=attn.device, dtype=torch.bool).unsqueeze(0)
            attn = attn.masked_fill(eye, 0.0)

        return x, attn


class PredictorHead(nn.Module):
    def __init__(self, group_names: List[str], in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.group_names = list(group_names)
        self.heads = nn.ModuleDict(
            {
                g: nn.Sequential(
                    nn.LayerNorm(in_dim),
                    nn.Linear(in_dim, in_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(in_dim, out_dim),
                )
                for g in self.group_names
            }
        )

    def forward_group(self, z: torch.Tensor, group_name: str) -> torch.Tensor:
        return self.heads[group_name](z)


class FixedTeacherMaskedGlobalChannelLatentModel(nn.Module):

    def __init__(
        self,
        channel_names: List[str],
        group_names: List[str],
        group_to_ch: List[List[int]],
        teacher_checkpoint: str | None,
        model_cfg,
    ):
        super().__init__()
        self.channel_names = list(channel_names)
        self.group_names = list(group_names)
        self.group_to_ch = [list(map(int, idxs)) for idxs in group_to_ch]

        self.C = len(self.channel_names)
        self.G = len(self.group_names)
        self.num_channels = self.C
        self.emb_dim = int(model_cfg.emb_dim)
        self.target_dim = int(getattr(model_cfg, "target_dim", 64))

        if self.C < 2:
            raise ValueError("Masked global graph setup requires at least 2 channels.")

        ch2g = np.full((self.C,), -1, dtype=np.int64)
        for g_idx, idxs in enumerate(self.group_to_ch):
            for ch in idxs:
                ch2g[int(ch)] = g_idx
        if not (ch2g >= 0).all():
            raise ValueError("Every channel must belong to exactly one group.")
        self.register_buffer("ch2g", torch.from_numpy(ch2g).long(), persistent=False)

        self.channel_group_names = [self.group_names[int(ch2g[ch])] for ch in range(self.C)]

        dropout = float(model_cfg.dropout)
        graph_heads = int(getattr(model_cfg, "graph_heads", getattr(model_cfg, "attn_heads", 1)))
        freeze_teacher_projector = bool(getattr(model_cfg, "freeze_teacher_projector", True))
        id_bias_scale = float(getattr(model_cfg, "id_bias_scale", 0.10))

        self.stem = GroupSpecificStem(
            group_names=self.group_names,
            stem_dim=int(model_cfg.stem_dim),
            dropout=dropout,
        )
        self.tcn = SharedTCN(
            in_ch=int(model_cfg.stem_dim),
            hidden=int(model_cfg.tcn_hidden),
            out_ch=self.emb_dim,
            levels=int(model_cfg.tcn_levels),
            dropout=dropout,
        )
        self.pool = WindowPooling()

        self.teacher_projector = TeacherProjector(
            group_names=self.group_names,
            in_dim=2 * self.emb_dim,
            out_dim=self.target_dim,
            freeze=freeze_teacher_projector,
        )
        self._load_fixed_teacher_projector(teacher_checkpoint)

        self.token_projection = TokenProjection(
            in_dim=2 * self.emb_dim,
            token_dim=self.emb_dim,
            n_groups=self.G,
            n_channels=self.C,
            id_bias_scale=id_bias_scale,
        )
        self.graph_block = InteractionOnlyGlobalGraphBlock(
            d=self.emb_dim,
            num_heads=graph_heads,
            dropout=dropout,
        )
        self.predictor = PredictorHead(
            group_names=self.group_names,
            in_dim=self.emb_dim,
            out_dim=self.target_dim,
            dropout=dropout,
        )

    def _load_fixed_teacher_projector(self, teacher_checkpoint: str | None) -> None:
        if teacher_checkpoint is None or str(teacher_checkpoint).strip() in {"", "null", "None"}:
            return

        artifact = load_teacher_artifact(str(teacher_checkpoint))

        if artifact.group_names and list(artifact.group_names) != self.group_names:
            raise ValueError(
                "Teacher artifact group_names do not match the current model. "
                f"artifact={artifact.group_names} model={self.group_names}"
            )
        if artifact.channel_names and list(artifact.channel_names) != self.channel_names:
            raise ValueError(
                "Teacher artifact channel_names do not match the current model. "
                f"artifact={artifact.channel_names} model={self.channel_names}"
            )
        if artifact.group_to_ch and [list(map(int, xs)) for xs in artifact.group_to_ch] != self.group_to_ch:
            raise ValueError("Teacher artifact group_to_ch does not match the current model.")

        if not artifact.teacher_projector_state_dict:
            raise ValueError(
                "Teacher artifact does not contain a compatible frozen teacher projector state_dict."
            )

        self.teacher_projector.load_state_dict(artifact.teacher_projector_state_dict, strict=True)

        for p in self.teacher_projector.parameters():
            p.requires_grad = False

    def _encode_all_channels(self, x: torch.Tensor) -> torch.Tensor:
        bsz, num_channels, _ = x.shape
        if num_channels != self.C:
            raise ValueError(f"Expected {self.C} channels, got {num_channels}.")

        hs = []
        for ch in range(self.C):
            group_name = self.channel_group_names[ch]
            x_ch = x[:, ch : ch + 1, :]
            s_ch = self.stem.forward_one(x_ch, group_name)
            u_ch = self.tcn(s_ch)
            h_ch = self.pool(u_ch)
            hs.append(h_ch)

        h = torch.stack(hs, dim=1)
        return h

    def _encode_window(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self._encode_all_channels(x)
        teacher_all = self.teacher_projector(h, self.ch2g)
        content_tokens = self.token_projection(h, self.ch2g)
        return h, teacher_all, content_tokens

    def _predict_from_latent(self, z_target: torch.Tensor, mask_ch: torch.Tensor) -> torch.Tensor:
        bsz = z_target.shape[0]
        pred = z_target.new_zeros((bsz, self.target_dim))
        target_groups = self.ch2g[mask_ch.long()]

        for g_idx, g_name in enumerate(self.group_names):
            take = target_groups == g_idx
            if int(take.sum().item()) == 0:
                continue
            pred[take] = self.predictor.forward_group(z_target[take], g_name)

        return pred

    def _predict_from_context(self, ctx: torch.Tensor, mask_ch: torch.Tensor) -> torch.Tensor:
        bsz = ctx.shape[0]
        batch_idx = torch.arange(bsz, device=ctx.device)
        z_target = ctx[batch_idx, mask_ch.long()]
        return self._predict_from_latent(z_target, mask_ch)

    def _forward_one_masked_channel(
        self,
        content_tokens: torch.Tensor,
        mask_ch_value: int,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        visible_idx = torch.arange(self.C, device=content_tokens.device, dtype=torch.long)
        visible_idx = visible_idx[visible_idx != int(mask_ch_value)]

        visible_content = content_tokens.index_select(1, visible_idx)
        visible_ch2g = self.ch2g.index_select(0, visible_idx)
        visible_values = self.token_projection.make_value_tokens(
            visible_content,
            visible_ch2g,
            channel_ids=visible_idx,
        )

        visible_ctx, attn_vis = self.graph_block(
            q_tokens=visible_content,
            k_tokens=visible_content,
            v_tokens=visible_values,
            return_attention=return_attention,
            diagonal_mask=True,
        )

        mask_vec = torch.full(
            (content_tokens.shape[0],),
            int(mask_ch_value),
            dtype=torch.long,
            device=content_tokens.device,
        )
        mask_query = self.token_projection.make_mask_query(mask_vec)

        masked_ctx, _ = self.graph_block(
            q_tokens=mask_query,
            k_tokens=visible_content,
            v_tokens=visible_ctx,
            return_attention=False,
            diagonal_mask=False,
        )
        masked_ctx = masked_ctx[:, 0, :]

        attn_full = None
        if return_attention:
            attn_full = content_tokens.new_zeros((content_tokens.shape[0], self.C, self.C))
            if attn_vis is not None:
                attn_full[:, visible_idx[:, None], visible_idx[None, :]] = attn_vis

        return masked_ctx, attn_full

    def _forward_from_encoded(
        self,
        content_tokens: torch.Tensor,
        teacher_all: torch.Tensor,
        mask_ch: torch.Tensor,
        return_attention: bool = False,
    ):
        mask_ch = mask_ch.long()
        batch_idx = torch.arange(content_tokens.shape[0], device=content_tokens.device)

        pred = content_tokens.new_zeros((content_tokens.shape[0], self.target_dim))
        attn_full = (
            content_tokens.new_zeros((content_tokens.shape[0], self.C, self.C))
            if return_attention
            else None
        )

        for mask_ch_value in torch.unique(mask_ch, sorted=True).tolist():
            take = mask_ch == int(mask_ch_value)
            if int(take.sum().item()) == 0:
                continue

            masked_ctx, attn_sub = self._forward_one_masked_channel(
                content_tokens=content_tokens[take],
                mask_ch_value=int(mask_ch_value),
                return_attention=return_attention,
            )
            pred[take] = self._predict_from_latent(masked_ctx, mask_ch[take])

            if return_attention and attn_full is not None and attn_sub is not None:
                attn_full[take] = attn_sub

        out = {
            "t_hat": pred,
            "t_target": teacher_all[batch_idx, mask_ch],
            "mask_ch": mask_ch,
        }
        if return_attention and attn_full is not None:
            out["global_attn"] = attn_full
        return out

    def forward(
        self,
        x: torch.Tensor,
        mask_ch: torch.Tensor,
        return_attention: bool = False,
        return_teacher: bool = False,
    ):
        if x.ndim != 3:
            raise ValueError(f"Expected x with shape [B, C, T], got {tuple(x.shape)}")
        if x.shape[1] != self.C:
            raise ValueError(f"Expected {self.C} channels, got {x.shape[1]}.")

        _, teacher_all, content_tokens = self._encode_window(x)
        out = self._forward_from_encoded(
            content_tokens=content_tokens,
            teacher_all=teacher_all,
            mask_ch=mask_ch,
            return_attention=return_attention,
        )
        if return_teacher:
            out["t_target_all"] = teacher_all
        return out

    def forward_all_masked_tasks(self, x: torch.Tensor, return_attention: bool = False):
        if x.ndim != 3:
            raise ValueError(f"Expected x with shape [B, C, T], got {tuple(x.shape)}")
        if x.shape[1] != self.C:
            raise ValueError(f"Expected {self.C} channels, got {x.shape[1]}.")

        _, teacher_all, content_tokens = self._encode_window(x)

        pred_all = x.new_zeros((x.shape[0], self.C, self.target_dim))
        attn_all = [] if return_attention else None

        for c in range(self.C):
            mask_ch = torch.full((x.shape[0],), c, dtype=torch.long, device=x.device)
            out_c = self._forward_from_encoded(
                content_tokens=content_tokens,
                teacher_all=teacher_all,
                mask_ch=mask_ch,
                return_attention=return_attention,
            )
            pred_all[:, c, :] = out_c["t_hat"]
            if return_attention:
                attn_all.append(out_c["global_attn"])

        out = {
            "t_hat_all": pred_all,
            "t_target_all": teacher_all,
        }
        if return_attention and attn_all is not None:
            out["attention_by_mask"] = torch.stack(attn_all, dim=1)
        return out

    @torch.no_grad()
    def predict_all_masked_tasks(self, x: torch.Tensor):
        self.eval()
        return self.forward_all_masked_tasks(x, return_attention=False)

    @torch.no_grad()
    def extract_full_graph(self, x: torch.Tensor, return_latents: bool = False):
        self.eval()

        if x.ndim != 3:
            raise ValueError(f"Expected x with shape [B, C, T], got {tuple(x.shape)}")
        if x.shape[1] != self.C:
            raise ValueError(f"Expected {self.C} channels, got {x.shape[1]}.")

        h, teacher_all, content_tokens = self._encode_window(x)

        value_tokens = self.token_projection.make_value_tokens(
            content_tokens,
            self.ch2g,
            channel_ids=torch.arange(self.C, device=x.device, dtype=torch.long),
        )
        ctx, attn = self.graph_block(
            q_tokens=content_tokens,
            k_tokens=content_tokens,
            v_tokens=value_tokens,
            return_attention=True,
            diagonal_mask=True,
        )

        out = {
            "global_attn": attn,
        }
        if return_latents:
            out["h_all"] = h
            out["ctx_all"] = ctx
            out["latent_all"] = ctx
            out["t_target_all"] = teacher_all
        return out

    @torch.no_grad()
    def extract_full_latents(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        out = self.extract_full_graph(x, return_latents=True)
        return out["latent_all"]

    @torch.no_grad()
    def predict_and_extract_attention(self, x: torch.Tensor):
        self.eval()
        pred = self.predict_all_masked_tasks(x)
        graph = self.extract_full_graph(x, return_latents=False)
        return {
            **pred,
            "global_attn": graph["global_attn"],
            # Legacy compatibility: keep a singleton mask axis in storage.
            "attention_by_mask": graph["global_attn"].unsqueeze(1),
        }

    @torch.no_grad()
    def extract_attention(self, x: torch.Tensor):
        self.eval()
        out = self.predict_and_extract_attention(x)
        return [
            {
                "mask_index": None,
                "attention": out["global_attn"],
                "t_hat": out["t_hat_all"],
                "t_target": out["t_target_all"],
            }
        ]


def _model_cfg_to_dict(model_cfg) -> Dict[str, Any]:
    return {
        "stem_dim": int(getattr(model_cfg, "stem_dim", 32)),
        "emb_dim": int(getattr(model_cfg, "emb_dim", 128)),
        "tcn_hidden": int(getattr(model_cfg, "tcn_hidden", 64)),
        "tcn_levels": int(getattr(model_cfg, "tcn_levels", 4)),
        "target_dim": int(getattr(model_cfg, "target_dim", 64)),
        "graph_heads": int(getattr(model_cfg, "graph_heads", getattr(model_cfg, "attn_heads", 1))),
        "dropout": float(getattr(model_cfg, "dropout", 0.1)),
        "freeze_teacher_projector": bool(getattr(model_cfg, "freeze_teacher_projector", True)),
        "id_bias_scale": float(getattr(model_cfg, "id_bias_scale", 0.10)),
    }


def _model_cfg_from_dict(cfg_dict: Dict[str, Any] | None):
    defaults = _model_cfg_to_dict(SimpleNamespace())
    if cfg_dict:
        defaults.update(dict(cfg_dict))
    return SimpleNamespace(**defaults)


def export_trained_model_artifact(
    model: nn.Module,
    output_path: str,
    *,
    model_cfg,
    channel_names: List[str],
    group_names: List[str],
    group_to_ch: List[List[int]],
    teacher_checkpoint: str | None = None,
    metadata: Dict[str, Any] | None = None,
) -> str:
    output_path = str(output_path)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "artifact_type": TRAINED_MODEL_ARTIFACT_TYPE,
        "model_class": "FixedTeacherMaskedGlobalChannelLatentModel",
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_cfg": _model_cfg_to_dict(model_cfg),
        "channel_names": list(channel_names),
        "group_names": list(group_names),
        "group_to_ch": [list(map(int, xs)) for xs in group_to_ch],
        "teacher_checkpoint": (
            None
            if teacher_checkpoint is None or str(teacher_checkpoint).strip() in {"", "null", "None"}
            else str(teacher_checkpoint)
        ),
        "num_channels": int(len(channel_names)),
        "num_groups": int(len(group_names)),
        "num_parameters_total": int(sum(p.numel() for p in model.parameters())),
        "num_parameters_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "metadata": dict(metadata or {}),
    }

    torch.save(artifact, output_path)
    return output_path


def load_trained_model_artifact(
    path: str,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    payload = torch.load(path, map_location=map_location)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a dict artifact at {path}, got {type(payload)!r}")
    return payload


def get_trained_model_spec(
    path: str,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    payload = load_trained_model_artifact(path, map_location=map_location)
    return {
        "artifact_type": payload.get("artifact_type"),
        "model_class": payload.get("model_class", "FixedTeacherMaskedGlobalChannelLatentModel"),
        "model_cfg": dict(payload.get("model_cfg", {})),
        "channel_names": list(payload.get("channel_names", [])),
        "group_names": list(payload.get("group_names", [])),
        "group_to_ch": [list(map(int, xs)) for xs in payload.get("group_to_ch", [])],
        "num_channels": int(payload.get("num_channels", len(payload.get("channel_names", [])))),
        "num_groups": int(payload.get("num_groups", len(payload.get("group_names", [])))),
        "num_parameters_total": int(payload.get("num_parameters_total", 0)),
        "num_parameters_trainable": int(payload.get("num_parameters_trainable", 0)),
        "teacher_checkpoint": payload.get("teacher_checkpoint"),
        "metadata": dict(payload.get("metadata", {})),
    }


def load_trained_model_from_artifact(
    path: str,
    map_location: str | torch.device = "cpu",
):
    payload = load_trained_model_artifact(path, map_location=map_location)

    channel_names = list(payload.get("channel_names", []))
    group_names = list(payload.get("group_names", []))
    group_to_ch = [list(map(int, xs)) for xs in payload.get("group_to_ch", [])]
    if not channel_names or not group_names or not group_to_ch:
        raise ValueError("Artifact is missing channel/group topology needed to rebuild the model.")

    model = FixedTeacherMaskedGlobalChannelLatentModel(
        channel_names=channel_names,
        group_names=group_names,
        group_to_ch=group_to_ch,
        teacher_checkpoint=None,
        model_cfg=_model_cfg_from_dict(payload.get("model_cfg", {})),
    )

    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, dict):
        state_dict = payload.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Artifact does not contain a model_state_dict.")

    model.load_state_dict(state_dict, strict=True)

    if map_location is not None:
        device = torch.device(map_location) if not isinstance(map_location, torch.device) else map_location
        model = model.to(device)

    model.eval()
    return model, payload


MaskedGlobalChannelLatentModel = FixedTeacherMaskedGlobalChannelLatentModel
