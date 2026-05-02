from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import WindowDataset


def extract_attention_graph_outputs(
    model,
    meta_eval,
    prepared,
    batch_size: int,
    num_workers: int,
    device,
):
    ds = WindowDataset(meta_eval, prepared=prepared)

    pin_memory = bool(getattr(device, "type", str(device)) == "cuda")
    persistent_workers = int(num_workers) > 0

    loader_kwargs = {
        "batch_size": int(batch_size),
        "shuffle": False,
        "num_workers": int(num_workers),
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
    }
    if int(num_workers) > 0:
        loader_kwargs["prefetch_factor"] = 2

    loader = DataLoader(ds, **loader_kwargs)

    subject_ids = []
    start_indices = []
    session_ids = []
    labels_rows = []
    global_attn_parts = []
    t_hat_parts = []
    t_target_parts = []
    latent_parts = []

    model.eval()

    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device, non_blocking=True)

            preds = model.predict_all_masked_tasks(x)
            graph = model.extract_full_graph(x, return_latents=True)

            t_hat_parts.append(preds["t_hat_all"].detach().cpu().numpy())
            t_target_parts.append(preds["t_target_all"].detach().cpu().numpy())
            global_attn_parts.append(graph["global_attn"].detach().cpu().numpy())
            latent_parts.append(graph["latent_all"].detach().cpu().numpy())

            subject_ids.append(np.asarray(batch["subject_id"]))
            start_indices.append(np.asarray(batch["start_idx"]))
            session_ids.append(np.asarray(batch.get("session_id", []), dtype=str))
            labels_rows.append(np.asarray(batch["labels"]))

    n = int(meta_eval["subj_idx"].shape[0])
    c = int(len(prepared.channel_names))
    d = int(getattr(model, "emb_dim", 0))

    global_attn = (
        np.concatenate(global_attn_parts, axis=0)
        if global_attn_parts
        else np.zeros((n, c, c), dtype=np.float32)
    )

    latent_all = (
        np.concatenate(latent_parts, axis=0)
        if latent_parts
        else np.zeros((n, c, d), dtype=np.float32)
    )

    return {
        "global_attn": global_attn,
        # Legacy compatibility for existing visualization helpers.
        "attention_by_mask": global_attn[:, None, :, :],
        "subject_id": np.concatenate(subject_ids, axis=0) if subject_ids else np.zeros((0,), dtype=np.int64),
        "start_idx": np.concatenate(start_indices, axis=0) if start_indices else np.zeros((0,), dtype=np.int64),
        "session_id": np.concatenate(session_ids, axis=0) if session_ids else np.asarray([], dtype=str),
        "labels_matrix": (
            np.concatenate(labels_rows, axis=0)
            if labels_rows and labels_rows[0].size > 0
            else np.zeros((n, 0), dtype=np.float32)
        ),
        "t_hat_all": np.concatenate(t_hat_parts, axis=0) if t_hat_parts else np.zeros((0, 0, 0), dtype=np.float32),
        "t_target_all": np.concatenate(t_target_parts, axis=0) if t_target_parts else np.zeros((0, 0, 0), dtype=np.float32),
        "latent_all": latent_all,
    }


def save_attention_graph_npz(
    output_path: str,
    extracted,
    prepared,
    split_name: str,
    experiment_name: str,
    target_hz: float | None = None,
    window_sec: float | None = None,
    stride_sec: float | None = None,
):
    output_path = str(output_path)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    global_attn = extracted["global_attn"].astype(np.float32).copy()

    if global_attn.size > 0:
        c = global_attn.shape[-1]
        diag_idx = np.arange(c)
        global_attn[:, diag_idx, diag_idx] = 0.0

    attention_by_mask = global_attn[:, None, :, :]

    np.savez(
        output_path,
        global_attn=global_attn,
        attention_by_mask=attention_by_mask,
        subject_id=extracted["subject_id"].astype(np.int64),
        start_idx=extracted["start_idx"].astype(np.int64),
        session_id=np.asarray(extracted.get("session_id", []), dtype=str),
        labels_matrix=extracted["labels_matrix"].astype(np.float32),
        t_hat_all=extracted["t_hat_all"].astype(np.float32),
        t_target_all=extracted["t_target_all"].astype(np.float32),
        latent_all=extracted["latent_all"].astype(np.float32),
        channel_names=np.asarray(prepared.channel_names, dtype=object),
        group_names=np.asarray(prepared.group_names, dtype=object),
        group_to_ch=np.asarray(prepared.group_to_ch, dtype=object),
        split_name=np.asarray(split_name, dtype=object),
        label_names=np.asarray(prepared.label_names, dtype=object),
        experiment_name=np.asarray(experiment_name, dtype=object),
        graph_mode=np.asarray("full_observed_interaction_only", dtype=object),
        target_hz=np.asarray(target_hz if target_hz is not None else np.nan, dtype=np.float32),
        window_sec=np.asarray(window_sec if window_sec is not None else np.nan, dtype=np.float32),
        stride_sec=np.asarray(stride_sec if stride_sec is not None else np.nan, dtype=np.float32),
    )
