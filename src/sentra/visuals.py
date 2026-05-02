from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np


def _load_npz(npz_path: str):
    data = np.load(npz_path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def _to_string_list(x) -> List[str]:
    arr = np.asarray(x)
    out = []
    for v in arr.tolist():
        if isinstance(v, bytes):
            out.append(v.decode("utf-8"))
        else:
            out.append(str(v))
    return out


def _coerce_optional_float(x, default: float | None = None) -> float | None:
    if x is None:
        return default
    try:
        v = float(x)
    except Exception:
        return default
    if not np.isfinite(v):
        return default
    return v


def _ensure_dep_ch_raw(attention_by_mask: np.ndarray) -> np.ndarray:
    attn = np.asarray(attention_by_mask, dtype=np.float32)

    if attn.ndim == 4:
        if attn.shape[-1] != attn.shape[-2]:
            raise ValueError(f"Unexpected 4D attention shape: {attn.shape}")
        return attn.mean(axis=1)

    if attn.ndim == 3:
        if attn.shape[-1] != attn.shape[-2]:
            raise ValueError(f"Unexpected 3D attention shape: {attn.shape}")
        return attn

    raise ValueError(f"attention_by_mask must be 3D or 4D, got shape {attn.shape}")


def _zero_diag_batch(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32).copy()

    if a.ndim == 2:
        n = a.shape[0]
        a[np.arange(n), np.arange(n)] = 0.0
        return a

    if a.ndim == 3:
        n = a.shape[1]
        a[:, np.arange(n), np.arange(n)] = 0.0
        return a

    raise ValueError(f"Expected 2D or 3D square array, got shape={a.shape}")


def _mean_attention_matrix(attention_by_mask: np.ndarray) -> np.ndarray:
    if attention_by_mask.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    mat = attention_by_mask.mean(axis=(0, 1))
    np.fill_diagonal(mat, 0.0)
    return mat


def _batch_channel_dep_to_group_dep(dep_ch_to_from: np.ndarray, group_to_ch: List[List[int]]) -> np.ndarray:
    dep = np.asarray(dep_ch_to_from, dtype=np.float32)
    n, c, _ = dep.shape
    g = len(group_to_ch)
    out = np.zeros((n, g, g), dtype=np.float32)

    for g_to, tgt_idx in enumerate(group_to_ch):
        rows = dep[:, tgt_idx, :]
        for g_from, src_idx in enumerate(group_to_ch):
            out[:, g_to, g_from] = rows[:, :, src_idx].sum(axis=2).mean(axis=1)

    return out


def _to_from_to(a_to_from: np.ndarray) -> np.ndarray:
    return a_to_from.T


def _infer_relative_minutes(start_idx: np.ndarray, stride_sec: float | None, target_hz: float | None = None) -> np.ndarray:
    start_idx = np.asarray(start_idx, dtype=float)
    if start_idx.size == 0:
        return np.zeros((0,), dtype=float)

    if target_hz is not None and np.isfinite(target_hz) and target_hz > 0:
        return ((start_idx - start_idx[0]) / float(target_hz)) / 60.0

    stride_sec = 1.0 if stride_sec is None else float(stride_sec)
    return (np.arange(len(start_idx), dtype=float) * stride_sec) / 60.0


def _subject_indices(
    subject_ids: np.ndarray,
    start_idx: np.ndarray,
    subject_id: int,
    session_ids: np.ndarray | None = None,
    session_id: int | str | None = None,
) -> np.ndarray:
    mask = np.asarray(subject_ids).astype(int) == int(subject_id)
    if session_id is not None and session_ids is not None:
        mask &= np.asarray(session_ids) == session_id
    idx = np.where(mask)[0]
    if idx.size == 0:
        if session_id is None:
            raise ValueError(f"No windows for subject_id={subject_id}")
        raise ValueError(f"No windows for subject_id={subject_id}, session_id={session_id}")
    return idx[np.argsort(np.asarray(start_idx)[idx])]


def _edge_weight_to_from(a_to_from: np.ndarray, from_idx: int, to_idx: int) -> float:
    return float(a_to_from[to_idx, from_idx])


def _all_directed_edges(n: int):
    return [(i, j) for i in range(n) for j in range(n) if i != j]


def _build_edge_matrix_from_seq(d_seq_to_from: np.ndarray, names: list[str]):
    t, n, _ = d_seq_to_from.shape
    edges = _all_directed_edges(n)
    edge_labels = [f"{names[i]}→{names[j]}" for (i, j) in edges]

    d_seq_ft = np.transpose(d_seq_to_from, (0, 2, 1))
    e = np.zeros((len(edges), t), dtype=float)
    for e_idx, (i, j) in enumerate(edges):
        e[e_idx, :] = d_seq_ft[:, i, j]
    return e, edge_labels, edges


def _contiguous_true_spans(t_min: np.ndarray, mask: np.ndarray, stride_sec: float) -> List[Tuple[float, float]]:
    t_min = np.asarray(t_min, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    if len(t_min) != len(mask):
        raise ValueError("t_min and mask must have same length.")
    if len(t_min) == 0:
        return []

    win_width_min = float(stride_sec) / 60.0
    spans = []
    in_run = False
    run_start = None

    for i, flag in enumerate(mask):
        if flag and not in_run:
            in_run = True
            run_start = t_min[i]
        elif (not flag) and in_run:
            spans.append((run_start, t_min[i - 1] + win_width_min))
            in_run = False
            run_start = None

    if in_run:
        spans.append((run_start, t_min[-1] + win_width_min))

    return spans


def _session_boundary_positions(
    start_idx: np.ndarray,
    t_min: np.ndarray,
    *,
    stride_sec: float | None,
    target_hz: float | None,
    session_ids: np.ndarray | None = None,
) -> np.ndarray:
    start_idx = np.asarray(start_idx, dtype=np.int64)
    t_min = np.asarray(t_min, dtype=float)
    if start_idx.size <= 1:
        return np.zeros((0,), dtype=float)

    boundary_idx = []
    if session_ids is not None:
        session_ids = np.asarray(session_ids)
        if session_ids.shape[0] == start_idx.shape[0]:
            boundary_idx = np.where(session_ids[1:] != session_ids[:-1])[0] + 1

    if len(boundary_idx) == 0:
        if target_hz is not None and np.isfinite(target_hz) and target_hz > 0 and stride_sec is not None:
            expected_step = int(round(float(stride_sec) * float(target_hz)))
        elif stride_sec is not None:
            expected_step = int(round(float(stride_sec)))
        else:
            expected_step = 1
        diffs = np.diff(start_idx)
        boundary_idx = np.where(diffs != expected_step)[0] + 1

    return t_min[np.asarray(boundary_idx, dtype=np.int64)] if len(boundary_idx) > 0 else np.zeros((0,), dtype=float)


def _draw_session_lines(ax, x_positions: np.ndarray, *, label: str = "session boundary"):
    x_positions = np.asarray(x_positions, dtype=float)
    first = True
    for x in x_positions:
        ax.axvline(x, color="black", linestyle="-", linewidth=1.5, alpha=0.95, label=label if first else None)
        first = False


def save_loss_curve(history: dict, output_path: str):
    output_path = str(output_path)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    if "train_full_loss" in history:
        plt.plot(history["train_full_loss"], label="train_full_loss")
    if "val_full_loss" in history:
        plt.plot(history["val_full_loss"], label="val_full_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Selection Loss Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def load_graph_bundle(npz_path: str) -> dict:
    data = _load_npz(npz_path)

    dep_ch_raw = _ensure_dep_ch_raw(data["attention_by_mask"])
    dep_ch = _zero_diag_batch(dep_ch_raw)

    channel_names = _to_string_list(data["channel_names"])
    group_names = _to_string_list(data["group_names"])
    label_names = _to_string_list(data["label_names"])
    group_to_ch = data["group_to_ch"].tolist() if "group_to_ch" in data else None

    if group_to_ch is None:
        raise ValueError("NPZ missing group_to_ch. Update graphs.py to save it.")

    group_to_ch = [list(map(int, xs)) for xs in group_to_ch]
    dep_grp_raw = _batch_channel_dep_to_group_dep(dep_ch_raw, group_to_ch)
    dep_grp = _zero_diag_batch(dep_grp_raw)

    subject_id = np.asarray(data["subject_id"]).astype(int)
    start_idx = np.asarray(data["start_idx"]).astype(int)
    labels_matrix = np.asarray(data["labels_matrix"]).astype(np.float32)
    session_id = np.asarray(data["session_id"]) if "session_id" in data else None
    if session_id is not None and session_id.dtype.kind in {"S", "U", "O"}:
        session_id = np.asarray([v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in session_id], dtype=object)

    target_hz = _coerce_optional_float(data["target_hz"] if "target_hz" in data else None)
    window_sec = _coerce_optional_float(data["window_sec"] if "window_sec" in data else None)
    stride_sec = _coerce_optional_float(data["stride_sec"] if "stride_sec" in data else None, default=1.0)

    return {
        "dep_ch_raw": dep_ch_raw,
        "dep_ch": dep_ch,
        "dep_grp_raw": dep_grp_raw,
        "dep_grp": dep_grp,
        "channel_names": channel_names,
        "group_names": group_names,
        "group_to_ch": group_to_ch,
        "label_names": label_names,
        "subject_id": subject_id,
        "session_id": session_id,
        "start_idx": start_idx,
        "labels_matrix": labels_matrix,
        "target_hz": target_hz,
        "window_sec": window_sec,
        "stride_sec": stride_sec,
        "t_hat_all": np.asarray(data["t_hat_all"]).astype(np.float32) if "t_hat_all" in data else None,
        "t_target_all": np.asarray(data["t_target_all"]).astype(np.float32) if "t_target_all" in data else None,
        "latent_all": np.asarray(data["latent_all"]).astype(np.float32) if "latent_all" in data else None,
    }


def plot_heatmap(
    bundle: dict,
    title: str | None = None,
    level: str = "channel",
    subject_id: int | str | None = None,
    session_id: int | str | None = None,
    vmin=None,
    vmax=None,
    hide_diag: bool = True,
):
    subject_ids = np.asarray(bundle["subject_id"]).astype(int)
    session_ids = bundle.get("session_id")

    if level == "channel":
        dep = np.asarray(bundle["dep_ch"], dtype=np.float32)
        names = list(bundle["channel_names"])
        tag = "zero-diag"
    elif level == "group":
        dep = np.asarray(bundle["dep_grp_raw"], dtype=np.float32)
        names = list(bundle["group_names"])
        tag = "raw-group"
    else:
        raise ValueError("level must be 'channel' or 'group'")

    if dep.ndim == 3:
        mask = np.ones(dep.shape[0], dtype=bool)
        subject_tag = "all subjects"
        if subject_id is not None and subject_id != "all":
            subject_id = int(subject_id)
            mask &= subject_ids == subject_id
            subject_tag = f"subject {subject_id}"
        if session_id is not None and session_ids is not None:
            mask &= np.asarray(session_ids) == session_id
            subject_tag += f" | session {session_id}"
        if not mask.any():
            raise RuntimeError("No rows found for the requested subject/session filter")
        mat = dep[mask].mean(axis=0).copy()
        n = int(mask.sum())
    elif dep.ndim == 2:
        mat = dep.copy()
        subject_tag = "pre-aggregated"
        n = None
    else:
        raise ValueError(f"Expected dep matrix to have ndim 2 or 3, got {dep.ndim}")

    a = _to_from_to(np.asarray(mat, dtype=np.float32))

    cmap = plt.cm.viridis.copy()
    if hide_diag and a.shape[0] == a.shape[1]:
        a = np.ma.array(a, mask=np.eye(a.shape[0], dtype=bool))
        cmap.set_bad(color="white")

    if title is None:
        suffix = f" (n={n})" if n is not None else ""
        title = f"{level} | {subject_tag} | {tag}{suffix}"

    plt.figure(figsize=(7, 6))
    plt.imshow(a, aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)
    plt.colorbar()
    plt.xticks(range(len(names)), names, rotation=45, ha="right")
    plt.yticks(range(len(names)), names)
    plt.title(title)
    plt.xlabel("to")
    plt.ylabel("from")
    plt.tight_layout()
    plt.show()


def plot_label_difference_heatmap(
    bundle: dict,
    label_name: str,
    value_a: float,
    value_b: float,
    level: str = "channel",
    subject_id: int | str | None = None,
    session_id: int | str | None = None,
):
    labels_matrix = np.asarray(bundle["labels_matrix"], dtype=np.float32)
    label_names = list(bundle["label_names"])
    subject_ids = np.asarray(bundle["subject_id"]).astype(int)
    session_ids = bundle.get("session_id")

    if label_name not in label_names:
        raise ValueError(f"Label '{label_name}' not found in label_names")

    if level == "channel":
        dep = np.asarray(bundle["dep_ch"], dtype=np.float32)
        names = list(bundle["channel_names"])
    elif level == "group":
        dep = np.asarray(bundle["dep_grp_raw"], dtype=np.float32)
        names = list(bundle["group_names"])
    else:
        raise ValueError("level must be 'channel' or 'group'")

    label_idx = label_names.index(label_name)
    y = labels_matrix[:, label_idx]

    mask_a = np.isclose(y, value_a)
    mask_b = np.isclose(y, value_b)

    subject_mask = np.ones(len(y), dtype=bool)
    subject_tag = "all subjects"
    if subject_id is not None and subject_id != "all":
        subject_id = int(subject_id)
        subject_mask &= subject_ids == subject_id
        subject_tag = f"subject {subject_id}"
    if session_id is not None and session_ids is not None:
        subject_mask &= np.asarray(session_ids) == session_id
        subject_tag += f" | session {session_id}"
    if not subject_mask.any():
        raise RuntimeError(f"No rows found for requested filter: {subject_tag}")

    mask_a &= subject_mask
    mask_b &= subject_mask

    n_a = int(mask_a.sum())
    n_b = int(mask_b.sum())

    if n_a == 0 or n_b == 0:
        raise RuntimeError(
            f"One of the requested subsets is empty after filtering "
            f"({subject_tag}, {label_name}={value_a} -> {n_a}, {label_name}={value_b} -> {n_b})"
        )

    mat_a = dep[mask_a].mean(axis=0).copy()
    mat_b = dep[mask_b].mean(axis=0).copy()
    diff = mat_a - mat_b

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    titles = [
        f"{level} | {subject_tag}\n{label_name}={value_a} (n={n_a})",
        f"{level} | {subject_tag}\n{label_name}={value_b} (n={n_b})",
        f"{level} | {subject_tag}\nDifference",
    ]

    for ax, mat, title in zip(axes, [mat_a, mat_b, diff], titles):
        show_mat = np.ma.array(mat, mask=np.eye(mat.shape[0], dtype=bool))
        im = ax.imshow(show_mat, aspect="auto")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=90)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        ax.set_title(title)
        ax.set_xlabel("to")
        ax.set_ylabel("from")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()


def plot_activity_over_time(t_min, y_seq, title_prefix="", label_map: Optional[dict] = None):
    plt.figure(figsize=(10, 2.8))
    plt.step(t_min, y_seq, where="post")
    yvals = sorted(set(np.asarray(y_seq).tolist()))
    if label_map is not None:
        plt.yticks(yvals, [label_map.get(v, str(v)) for v in yvals])
    plt.xlabel("time (min, relative)")
    plt.ylabel("activity label")
    plt.title(title_prefix + "Activity over time")
    plt.tight_layout()
    plt.show()


def plot_edge_over_time_channel(
    bundle: dict,
    subject_id: int,
    from_name: str,
    to_name: str,
    label_index: int = 0,
    session_id: int | str | None = None,
    show_session_lines: bool = False,
):
    idx = _subject_indices(bundle["subject_id"], bundle["start_idx"], subject_id, bundle.get("session_id"), session_id)
    d_seq = bundle["dep_ch"][idx]
    t_min = _infer_relative_minutes(bundle["start_idx"][idx], bundle["stride_sec"], bundle["target_hz"])

    i_from = bundle["channel_names"].index(from_name)
    i_to = bundle["channel_names"].index(to_name)
    w = np.array([_edge_weight_to_from(d_seq[k], i_from, i_to) for k in range(len(idx))], dtype=float)

    plt.figure(figsize=(10, 3.2))
    plt.plot(t_min, w)
    if show_session_lines:
        boundaries = _session_boundary_positions(
            bundle["start_idx"][idx],
            t_min,
            stride_sec=bundle["stride_sec"],
            target_hz=bundle["target_hz"],
            session_ids=bundle.get("session_id")[idx] if bundle.get("session_id") is not None else None,
        )
        _draw_session_lines(plt.gca(), boundaries)
    plt.xlabel("time (min, relative)")
    plt.ylabel("dependency weight")
    session_suffix = f" | session {session_id}" if session_id is not None else ""
    plt.title(f"Channel dependency over time: {from_name} → {to_name} | subject {subject_id}{session_suffix}")
    plt.tight_layout()
    plt.show()

    if bundle["labels_matrix"].shape[1] > label_index:
        plot_activity_over_time(t_min, bundle["labels_matrix"][idx, label_index], title_prefix=f"subject {subject_id}{session_suffix} | ")

def plot_edge_over_time_group(
    bundle: dict,
    subject_id: int,
    from_group: str,
    to_group: str,
    label_index: int = 0,
    session_id: int | str | None = None,
    show_session_lines: bool = False,
):
    idx = _subject_indices(bundle["subject_id"], bundle["start_idx"], subject_id, bundle.get("session_id"), session_id)
    t_min = _infer_relative_minutes(bundle["start_idx"][idx], bundle["stride_sec"], bundle["target_hz"])

    g_from = bundle["group_names"].index(from_group)
    g_to = bundle["group_names"].index(to_group)
    yv = bundle["dep_grp"][idx, g_to, g_from]

    plt.figure(figsize=(10, 3.2))
    plt.plot(t_min, yv)
    if show_session_lines:
        boundaries = _session_boundary_positions(
            bundle["start_idx"][idx],
            t_min,
            stride_sec=bundle["stride_sec"],
            target_hz=bundle["target_hz"],
            session_ids=bundle.get("session_id")[idx] if bundle.get("session_id") is not None else None,
        )
        _draw_session_lines(plt.gca(), boundaries)
    plt.xlabel("time (min, relative)")
    plt.ylabel("dependency weight")
    session_suffix = f" | session {session_id}" if session_id is not None else ""
    plt.title(f"Group dependency over time: {from_group} → {to_group} | subject {subject_id}{session_suffix}")
    plt.tight_layout()
    plt.show()

    if bundle["labels_matrix"].shape[1] > label_index:
        plot_activity_over_time(t_min, bundle["labels_matrix"][idx, label_index], title_prefix=f"subject {subject_id}{session_suffix} | ")



def plot_dynamic_edge_map(
    bundle: dict,
    subject_id: int,
    level: str = "channel",
    top_k: int = 24,
    session_id: int | str | None = None,
    show_session_lines: bool = False,
):
    idx = _subject_indices(bundle["subject_id"], bundle["start_idx"], subject_id, bundle.get("session_id"), session_id)
    t_min = _infer_relative_minutes(bundle["start_idx"][idx], bundle["stride_sec"], bundle["target_hz"])

    if level == "channel":
        d_seq = bundle["dep_ch"][idx]
        names = bundle["channel_names"]
    elif level == "group":
        d_seq = bundle["dep_grp"][idx]
        names = bundle["group_names"]
    else:
        raise ValueError("level must be 'channel' or 'group'")

    e, edge_labels, _ = _build_edge_matrix_from_seq(d_seq, names)

    top_k = min(int(top_k), e.shape[0])
    var = e.var(axis=1)
    chosen = np.argsort(var)[-top_k:][::-1]
    e_ch = e[chosen]
    labels_ch = [edge_labels[i] for i in chosen]

    plt.figure(figsize=(12, 0.28 * top_k + 3))
    plt.imshow(e_ch, aspect="auto")
    plt.colorbar(label="dependency weight")
    session_suffix = f" | session {session_id}" if session_id is not None else ""
    plt.title(f"Dynamic edge-time map | {level} | subject {subject_id}{session_suffix}")

    step = max(1, len(t_min) // 10)
    xticks = np.arange(0, len(t_min), step)
    plt.xticks(xticks, [f"{t_min[i]:.1f}" for i in xticks], rotation=0)
    if show_session_lines and len(t_min) > 0:
        boundaries = _session_boundary_positions(
            bundle["start_idx"][idx],
            t_min,
            stride_sec=bundle["stride_sec"],
            target_hz=bundle["target_hz"],
            session_ids=bundle.get("session_id")[idx] if bundle.get("session_id") is not None else None,
        )
        for x in boundaries:
            plt.axvline(x=np.interp(x, t_min, np.arange(len(t_min))), color="black", linewidth=1.5)
    plt.xlabel("time (min, relative)")
    plt.yticks(np.arange(top_k), labels_ch)
    plt.ylabel("directed edge (top var)")
    plt.tight_layout()
    plt.show()



def plot_dynamic_edge_map_subset(
    bundle: dict,
    subject_id: int,
    subset_names: List[str],
    top_k: int = 12,
    session_id: int | str | None = None,
    show_session_lines: bool = False,
):
    idx = _subject_indices(bundle["subject_id"], bundle["start_idx"], subject_id, bundle.get("session_id"), session_id)
    t_min = _infer_relative_minutes(bundle["start_idx"][idx], bundle["stride_sec"], bundle["target_hz"])

    subset_names = [n for n in subset_names if n in bundle["channel_names"]]
    subset_idx = [bundle["channel_names"].index(n) for n in subset_names]
    if len(subset_idx) < 2:
        raise ValueError("Need at least 2 channels in subset_names")

    d_seq = bundle["dep_ch"][idx][:, subset_idx][:, :, subset_idx]
    e, edge_labels, _ = _build_edge_matrix_from_seq(d_seq, subset_names)

    top_k = min(int(top_k), e.shape[0])
    var = e.var(axis=1)
    chosen = np.argsort(var)[-top_k:][::-1]
    e_ch = e[chosen]
    labels_ch = [edge_labels[i] for i in chosen]

    plt.figure(figsize=(12, 0.28 * top_k + 3))
    plt.imshow(e_ch, aspect="auto")
    plt.colorbar(label="dependency weight")
    session_suffix = f" | session {session_id}" if session_id is not None else ""
    plt.title(f"Dynamic edge-time map | subset={subset_names} | subject {subject_id}{session_suffix}")

    step = max(1, len(t_min) // 10)
    xticks = np.arange(0, len(t_min), step)
    plt.xticks(xticks, [f"{t_min[i]:.1f}" for i in xticks], rotation=0)
    if show_session_lines and len(t_min) > 0:
        boundaries = _session_boundary_positions(
            bundle["start_idx"][idx],
            t_min,
            stride_sec=bundle["stride_sec"],
            target_hz=bundle["target_hz"],
            session_ids=bundle.get("session_id")[idx] if bundle.get("session_id") is not None else None,
        )
        for x in boundaries:
            plt.axvline(x=np.interp(x, t_min, np.arange(len(t_min))), color="black", linewidth=1.5)
    plt.xlabel("time (min, relative)")
    plt.yticks(np.arange(top_k), labels_ch)
    plt.ylabel("directed edge (top var)")
    plt.tight_layout()
    plt.show()



def plot_target_error_over_time(
    bundle: dict,
    subject_id: int,
    target_name: str,
    metric: str = "mse",
    session_id: int | str | None = None,
    show_session_lines: bool = False,
):
    if (bundle["t_hat_all"] is None) or (bundle["t_target_all"] is None):
        raise ValueError("This NPZ does not contain t_hat_all / t_target_all.")

    idx = _subject_indices(bundle["subject_id"], bundle["start_idx"], subject_id, bundle.get("session_id"), session_id)
    t_min = _infer_relative_minutes(bundle["start_idx"][idx], bundle["stride_sec"], bundle["target_hz"])

    c = bundle["channel_names"].index(target_name)
    err = bundle["t_hat_all"][idx, c, :] - bundle["t_target_all"][idx, c, :]

    if metric == "mse":
        yv = (err ** 2).mean(axis=1)
        ylabel = "latent MSE"
    elif metric == "mae":
        yv = np.abs(err).mean(axis=1)
        ylabel = "latent MAE"
    else:
        raise ValueError("metric must be 'mse' or 'mae'")

    plt.figure(figsize=(10, 3.2))
    plt.plot(t_min, yv)
    if show_session_lines:
        boundaries = _session_boundary_positions(
            bundle["start_idx"][idx],
            t_min,
            stride_sec=bundle["stride_sec"],
            target_hz=bundle["target_hz"],
            session_ids=bundle.get("session_id")[idx] if bundle.get("session_id") is not None else None,
        )
        _draw_session_lines(plt.gca(), boundaries)
    plt.xlabel("time (min, relative)")
    plt.ylabel(ylabel)
    session_suffix = f" | session {session_id}" if session_id is not None else ""
    plt.title(f"Target latent error over time | target={target_name} | subject {subject_id}{session_suffix}")
    plt.tight_layout()
    plt.show()


def _build_subset_positions(subset_names: List[str]):
    m = len(subset_names)
    theta = np.linspace(0, 2 * np.pi, m, endpoint=False)
    return {subset_names[i]: (float(np.cos(theta[i])), float(np.sin(theta[i]))) for i in range(m)}


def animate_group_network_over_time(
    bundle: dict,
    subject_id: int,
    top_k: int = 12,
    every: int = 1,
    out_mp4: Optional[str] = None,
    session_id: int | str | None = None,
):
    if out_mp4 is None:
        suffix = f"_session_{session_id}" if session_id is not None else ""
        out_mp4 = f"group_network_subject_{subject_id}{suffix}.mp4"

    idx0 = _subject_indices(bundle["subject_id"], bundle["start_idx"], subject_id, bundle.get("session_id"), session_id)
    idx = idx0[::max(1, int(every))]
    if len(idx) < 2:
        raise ValueError("Not enough windows for animation after subsampling.")

    d_seq = bundle["dep_grp"][idx]
    t, g, _ = d_seq.shape
    d_ft = np.transpose(d_seq, (0, 2, 1))

    edges = [(i, j) for i in range(g) for j in range(g) if i != j]
    labels = [f"{bundle['group_names'][i]}→{bundle['group_names'][j]}" for (i, j) in edges]
    e = np.stack([d_ft[:, i, j] for (i, j) in edges], axis=0)

    top_k = min(int(top_k), len(edges))
    var = e.var(axis=1)
    chosen = np.argsort(var)[-top_k:][::-1]
    chosen_edges = [edges[i] for i in chosen]
    chosen_labels = [labels[i] for i in chosen]
    e_ch = e[chosen]

    t_min = _infer_relative_minutes(bundle["start_idx"][idx], bundle["stride_sec"], bundle["target_hz"])

    theta = np.linspace(0, 2 * np.pi, g, endpoint=False)
    pos = {i: (float(np.cos(theta[i])), float(np.sin(theta[i]))) for i in range(g)}

    fig = plt.figure(figsize=(14, 7))
    axg = fig.add_axes([0.05, 0.10, 0.55, 0.85])
    axt = fig.add_axes([0.62, 0.10, 0.35, 0.85])

    session_suffix = f" | session {session_id}" if session_id is not None else ""
    axg.set_title(f"Group Dependency Graph | subject {subject_id}{session_suffix}")
    axg.axis("off")

    xs = [pos[i][0] for i in range(g)]
    ys = [pos[i][1] for i in range(g)]
    axg.scatter(xs, ys, s=1600, zorder=3)
    for i, name in enumerate(bundle["group_names"]):
        axg.text(pos[i][0], pos[i][1], name, ha="center", va="center", zorder=4, fontsize=11)

    arrow_patches = []
    for (i_from, i_to) in chosen_edges:
        p = FancyArrowPatch(
            posA=pos[i_from],
            posB=pos[i_to],
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=1.0,
            alpha=0.2,
            connectionstyle="arc3,rad=0.15",
            zorder=2,
        )
        axg.add_patch(p)
        arrow_patches.append(p)

    axt.axis("off")
    txt_time = axt.text(0.0, 0.95, "", transform=axt.transAxes, fontsize=11)
    txt_lines = [axt.text(0.0, 0.86 - k * (0.80 / top_k), "", transform=axt.transAxes, fontsize=10) for k in range(top_k)]

    w_min = float(np.min(e_ch))
    w_max = float(np.max(e_ch))
    if abs(w_max - w_min) < 1e-8:
        w_max = w_min + 1e-8

    def scale_width(w):
        return 0.8 + 6.0 * (w - w_min) / (w_max - w_min)

    def scale_alpha(w):
        return 0.15 + 0.85 * (w - w_min) / (w_max - w_min)

    def update(frame):
        txt_time.set_text(f"t={t_min[frame]:.2f} min")
        ws = e_ch[:, frame]
        for k, patch in enumerate(arrow_patches):
            wv = float(ws[k])
            patch.set_linewidth(scale_width(wv))
            patch.set_alpha(scale_alpha(wv))

        order = np.argsort(ws)[::-1]
        for line_idx in range(top_k):
            k = int(order[line_idx])
            txt_lines[line_idx].set_text(f"{chosen_labels[k]:<18} {ws[k]:.3f}")

        return arrow_patches + [txt_time] + txt_lines

    ani = animation.FuncAnimation(fig, update, frames=t, interval=250, blit=False)
    ani.save(out_mp4, writer="ffmpeg", dpi=150)
    plt.close(fig)


from typing import Optional, Tuple, Union

def plot_edge_with_event_overlay(
    bundle: dict,
    subject_id: int,
    from_name: str,
    to_name: str,
    *,
    level: str = "channel",
    label_index: int = 0,
    event_value: Union[int, float] = 1,
    session_id: int | str | None = None,
    show_session_lines: bool = True,
    figsize: Tuple[float, float] = (16, 3.8),
    linewidth: float = 1.8,
    event_alpha: float = 0.18,
):
    idx = _subject_indices(bundle["subject_id"], bundle["start_idx"], subject_id, bundle.get("session_id"), session_id)

    t_min = _infer_relative_minutes(
        bundle["start_idx"][idx],
        bundle["stride_sec"],
        bundle["target_hz"],
    )

    if level == "channel":
        names = bundle["channel_names"]
        mats = bundle["dep_ch"][idx]

        if from_name not in names:
            raise ValueError(f"{from_name!r} not found in channel_names.")
        if to_name not in names:
            raise ValueError(f"{to_name!r} not found in channel_names.")

        i_from = names.index(from_name)
        i_to = names.index(to_name)
        yv = np.array([_edge_weight_to_from(mats[k], i_from, i_to) for k in range(len(idx))], dtype=float)
        title = f"Channel dependency over time: {from_name} → {to_name} | subject {subject_id}"

    elif level == "group":
        names = bundle["group_names"]
        mats = bundle["dep_grp"][idx]

        if from_name not in names:
            raise ValueError(f"{from_name!r} not found in group_names.")
        if to_name not in names:
            raise ValueError(f"{to_name!r} not found in group_names.")

        g_from = names.index(from_name)
        g_to = names.index(to_name)
        yv = mats[:, g_to, g_from]
        title = f"Group dependency over time: {from_name} → {to_name} | subject {subject_id}"

    else:
        raise ValueError("level must be 'channel' or 'group'.")

    if session_id is not None:
        title += f" | session {session_id}"

    if label_index >= bundle["labels_matrix"].shape[1]:
        raise ValueError(
            f"label_index={label_index} out of range for labels_matrix with shape {bundle['labels_matrix'].shape}"
        )

    y_label = bundle["labels_matrix"][idx, label_index]
    event_mask = np.isclose(y_label, float(event_value))

    spans = _contiguous_true_spans(
        t_min=t_min,
        mask=event_mask,
        stride_sec=bundle["stride_sec"] if bundle["stride_sec"] is not None else 1.0,
    )

    fig, ax = plt.subplots(figsize=figsize)

    first_patch = True
    label_names = bundle.get("label_names", None)
    if label_names is not None and label_index < len(label_names):
        event_label_text = f"{label_names[label_index]} = {event_value}"
    else:
        event_label_text = f"label[{label_index}] = {event_value}"

    for x0, x1 in spans:
        ax.axvspan(
            x0,
            x1,
            color="red",
            alpha=event_alpha,
            lw=0,
            label=event_label_text if first_patch else None,
        )
        first_patch = False

    ax.plot(t_min, yv, linewidth=linewidth, label="dependency weight")

    if show_session_lines:
        boundaries = _session_boundary_positions(
            bundle["start_idx"][idx],
            t_min,
            stride_sec=bundle["stride_sec"],
            target_hz=bundle["target_hz"],
            session_ids=bundle.get("session_id")[idx] if bundle.get("session_id") is not None else None,
        )
        _draw_session_lines(ax, boundaries)

    ax.set_xlabel("time (min, relative)")
    ax.set_ylabel("dependency weight")
    ax.set_title(title)
    ax.legend(loc="best")
    plt.tight_layout()
    plt.show()


def plot_edge_with_event_overlay_channel(
    bundle: dict,
    subject_id: int,
    from_name: str,
    to_name: str,
    *,
    label_index: int = 0,
    event_value: Union[int, float] = 1,
    session_id: int | str | None = None,
    show_session_lines: bool = True,
):
    plot_edge_with_event_overlay(
        bundle=bundle,
        subject_id=subject_id,
        from_name=from_name,
        to_name=to_name,
        level="channel",
        label_index=label_index,
        event_value=event_value,
        session_id=session_id,
        show_session_lines=show_session_lines,
    )


def plot_edge_with_event_overlay_group(
    bundle: dict,
    subject_id: int,
    from_group: str,
    to_group: str,
    *,
    label_index: int = 0,
    event_value: Union[int, float] = 1,
    session_id: int | str | None = None,
    show_session_lines: bool = True,
):
    plot_edge_with_event_overlay(
        bundle=bundle,
        subject_id=subject_id,
        from_name=from_group,
        to_name=to_group,
        level="group",
        label_index=label_index,
        event_value=event_value,
        session_id=session_id,
        show_session_lines=show_session_lines,
    )


def plot_all_channel_edges_one_by_one(
    bundle: dict,
    subject_id: int,
    *,
    label_index: int = 0,
    event_value: Union[int, float] = 1,
    include_self: bool = False,
    only_upper: bool = False,
    max_plots: Optional[int] = None,
    session_id: int | str | None = None,
    show_session_lines: bool = True,
):
    channel_names = bundle["channel_names"]
    n_ch = len(channel_names)
    n_done = 0

    for i_from in range(n_ch):
        for i_to in range(n_ch):
            if not include_self and i_from == i_to:
                continue
            if only_upper and i_to <= i_from:
                continue

            from_name = channel_names[i_from]
            to_name = channel_names[i_to]
            print(f"Plotting {n_done + 1}: {from_name} -> {to_name}")

            plot_edge_with_event_overlay_channel(
                bundle=bundle,
                subject_id=subject_id,
                from_name=from_name,
                to_name=to_name,
                label_index=label_index,
                event_value=event_value,
                session_id=session_id,
                show_session_lines=show_session_lines,
            )

            n_done += 1
            if max_plots is not None and n_done >= max_plots:
                print(f"Stopped after {n_done} plots.")
                return

    print(f"Finished plotting {n_done} channel edges.")
