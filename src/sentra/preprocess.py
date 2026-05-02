from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly

from .records import SessionRecord, SubjectRecord


CACHE_VERSION = 6


@dataclass
class PreparedSubject:
    subject_id: int
    split: str
    x_path: str
    starts: np.ndarray
    labels_matrix: np.ndarray
    session_ids: np.ndarray
    num_samples: int
    signal_mu: np.ndarray
    signal_sd: np.ndarray


@dataclass
class PreparedData:
    subjects: List[PreparedSubject]
    channel_names: List[str]
    group_names: List[str]
    group_to_ch: List[List[int]]
    label_names: List[str]
    num_channels: int
    window_size: int
    stride_size: int
    final_mu: np.ndarray
    final_sd: np.ndarray
    split_cache_dir: str
    train_subject_ids: List[int]
    val_subject_ids: List[int]
    test_subject_ids: List[int]


def flatten_sensor_structure(sensor_structure: Dict[str, List[str]]):
    group_names = []
    channel_names = []

    for sensor, chs in sensor_structure.items():
        group_names.append(sensor)
        for ch in chs:
            channel_names.append(ch)

    return group_names, channel_names


def build_group_to_ch(channel_names: List[str], group_names: List[str], sensor_structure):
    group_to_ch = []

    for g in group_names:
        chs = sensor_structure[g]
        indices = [channel_names.index(c) for c in chs]
        group_to_ch.append(indices)

    return group_to_ch


def _channel_path_signature(ch) -> Dict:
    return {
        "name": str(ch.name),
        "sensor": str(ch.sensor),
        "hz": float(ch.hz),
        "path": os.path.abspath(str(ch.path)),
    }


def _label_path_signature(lb) -> Dict:
    return {
        "name": str(lb.name),
        "hz": float(lb.hz),
        "aggregation": str(lb.aggregation),
        "path": os.path.abspath(str(lb.path)),
    }


def _subject_path_signature(subject: SubjectRecord) -> Dict:
    payload = {
        "subject_id": int(subject.subject_id),
        "channels": sorted(
            [_channel_path_signature(ch) for ch in subject.channels],
            key=lambda x: (x["sensor"], x["name"], x["path"]),
        ),
        "labels": sorted(
            [_label_path_signature(lb) for lb in subject.labels],
            key=lambda x: (x["name"], x["path"]),
        ),
    }

    sessions = list(getattr(subject, "sessions", []) or [])
    if sessions:
        payload["sessions"] = [
            {
                "session_id": str(getattr(sess, "session_id", "")),
                "channels": sorted(
                    [_channel_path_signature(ch) for ch in sess.channels],
                    key=lambda x: (x["sensor"], x["name"], x["path"]),
                ),
                "labels": sorted(
                    [_label_path_signature(lb) for lb in sess.labels],
                    key=lambda x: (x["name"], x["path"]),
                ),
            }
            for sess in sorted(sessions, key=lambda s: str(getattr(s, "session_id", "")))
        ]

    return payload


def _safe_float_eq(a: float, b: float, atol: float = 1e-12) -> bool:
    return abs(float(a) - float(b)) <= atol


def _load_channel_array(path: str) -> np.ndarray:
    arr = np.asarray(np.load(path))
    arr = np.squeeze(arr)
    if arr.ndim != 1:
        raise ValueError(f"Channel file must be 1D after squeeze: {path} -> {arr.shape}")
    return arr.astype(np.float32, copy=False)


def _max_true_run(mask: np.ndarray) -> int:
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0 or not mask.any():
        return 0

    x = np.pad(mask.astype(np.int8), (1, 1), mode="constant")
    d = np.diff(x)
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return int(np.max(ends - starts))


def _repair_nonfinite_1d(
    arr: np.ndarray,
    *,
    path: str,
    subject_id: int,
    channel_name: str,
    hz: float,
    enabled: bool,
    max_nonfinite_fraction: float,
    max_nonfinite_run_sec: float,
) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32).copy()
    bad = ~np.isfinite(arr)

    if not bad.any():
        return arr.astype(np.float32, copy=False)

    bad_fraction = float(bad.mean())
    max_bad_run = _max_true_run(bad)
    max_bad_run_allowed = max(1, int(round(float(hz) * float(max_nonfinite_run_sec))))

    if bad.all():
        raise ValueError(
            f"Subject {subject_id} channel {channel_name} has all values non-finite: {path}"
        )

    if not bool(enabled):
        raise ValueError(
            f"Subject {subject_id} channel {channel_name} contains non-finite values and "
            f"repair_nonfinite is disabled: {path}"
        )

    if bad_fraction > float(max_nonfinite_fraction):
        raise ValueError(
            f"Subject {subject_id} channel {channel_name} has too many non-finite values "
            f"({bad_fraction:.4%} > {float(max_nonfinite_fraction):.4%}): {path}"
        )

    if max_bad_run > max_bad_run_allowed:
        raise ValueError(
            f"Subject {subject_id} channel {channel_name} has too long a non-finite run "
            f"({max_bad_run} samples > {max_bad_run_allowed}): {path}"
        )

    arr[bad] = np.nan
    idx = np.arange(arr.shape[0], dtype=np.int64)
    good = np.isfinite(arr)

    first_good = int(np.flatnonzero(good)[0])
    last_good = int(np.flatnonzero(good)[-1])

    arr[:first_good] = arr[first_good]
    arr[last_good + 1:] = arr[last_good]

    bad = ~np.isfinite(arr)
    good = np.isfinite(arr)

    if bad.any():
        arr[bad] = np.interp(idx[bad], idx[good], arr[good]).astype(np.float32)

    if not np.isfinite(arr).all():
        raise ValueError(
            f"Subject {subject_id} channel {channel_name} still contains non-finite values after repair: {path}"
        )

    return arr.astype(np.float32, copy=False)


def _load_label_array(path: str) -> np.ndarray:
    arr = np.asarray(np.load(path))
    arr = np.squeeze(arr)
    if arr.ndim != 1:
        raise ValueError(f"Label file must be 1D after squeeze: {path} -> {arr.shape}")
    return arr


def _rate_as_fraction(rate: float, max_denominator: int = 10000) -> Fraction:
    rate_f = float(rate)
    if rate_f <= 0:
        raise ValueError(f"Sampling rate must be positive, got {rate}")
    return Fraction(str(rate_f)).limit_denominator(max_denominator)


def _resample_factors(orig_hz: float, target_hz: float) -> Tuple[int, int]:
    if _safe_float_eq(orig_hz, target_hz):
        return 1, 1

    frac = _rate_as_fraction(target_hz) / _rate_as_fraction(orig_hz)
    return int(frac.numerator), int(frac.denominator)


def resample_to_hz(x: np.ndarray, orig_hz: float, target_hz: float) -> np.ndarray:
    x = np.asarray(x)

    if _safe_float_eq(orig_hz, target_hz):
        return x.astype(np.float32, copy=False)

    up, down = _resample_factors(orig_hz=orig_hz, target_hz=target_hz)

    if x.ndim == 1:
        return resample_poly(x, up, down).astype(np.float32)

    if x.ndim != 2:
        raise ValueError(f"resample_to_hz expects a 1D or 2D array, got {x.shape}")

    ys = [resample_poly(x[:, c], up, down) for c in range(x.shape[1])]
    return np.stack(ys, axis=1).astype(np.float32)


def resample_labels_nearest(
    labels: np.ndarray,
    orig_hz: float,
    target_hz: float,
    target_len: Optional[int] = None,
) -> np.ndarray:
    labels = np.asarray(labels)
    labels = np.squeeze(labels)
    if labels.ndim != 1:
        raise ValueError(f"resample_labels_nearest expects a 1D array, got {labels.shape}")

    if target_len is None:
        target_len = int(round(len(labels) * float(target_hz) / float(orig_hz)))

    idx = np.round(np.arange(int(target_len), dtype=np.float64) * float(orig_hz) / float(target_hz)).astype(np.int64)
    idx = np.clip(idx, 0, len(labels) - 1)
    return labels[idx]


def moving_average_1d(x: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if k <= 1:
        return x.astype(np.float32, copy=False)

    pad = int(k) // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    w = np.ones(int(k), dtype=np.float32) / float(k)
    y = np.convolve(xp, w, mode="valid")
    return y.astype(np.float32)


def moving_average_2d(x: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if k <= 1:
        return x.astype(np.float32, copy=False)
    ys = [moving_average_1d(x[:, c], int(k)) for c in range(x.shape[1])]
    return np.stack(ys, axis=1).astype(np.float32)


def window_mode(labels_1d: np.ndarray):
    labels_1d = np.asarray(labels_1d)
    if labels_1d.size == 0:
        return 0
    vals, counts = np.unique(labels_1d, return_counts=True)
    return vals[int(counts.argmax())]


def _expected_label_records(subjects: Sequence[SubjectRecord]):
    ordered = []
    seen = set()
    for subj in subjects:
        containers = list(getattr(subj, "sessions", []) or [])
        if not containers:
            containers = [subj]
        for container in containers:
            for lb in container.labels:
                if lb.name in seen:
                    continue
                seen.add(lb.name)
                ordered.append(lb)
    return ordered


def _subject_sessions(subj: SubjectRecord) -> List[SessionRecord]:
    sessions = list(getattr(subj, "sessions", []) or [])
    if sessions:
        return sessions
    return [SessionRecord(session_id="subject", channels=list(subj.channels), labels=list(subj.labels))]


def _validate_container_has_channels(
    channels,
    channel_names: Sequence[str],
    *,
    subject_id: int,
    session_id: str | None = None,
):
    available = {ch.name for ch in channels}
    missing = [ch for ch in channel_names if ch not in available]
    if not missing:
        return

    if session_id is None:
        raise ValueError(f"Subject {subject_id} is missing required channels: {missing}")
    raise ValueError(f"Subject {subject_id} session {session_id} is missing required channels: {missing}")


def _aggregate_window_labels(arr: np.ndarray, starts: np.ndarray, window_size: int, aggregation: str) -> np.ndarray:
    vals = []
    agg = str(aggregation).lower()
    for start in starts:
        seg = arr[int(start) : int(start) + int(window_size)]
        if agg == "mode":
            vals.append(window_mode(seg))
        elif agg == "mean":
            vals.append(float(np.mean(seg, dtype=np.float64)))
        elif agg == "max":
            vals.append(float(np.max(seg)))
        else:
            vals.append(seg[-1])
    return np.asarray(vals, dtype=np.float32)


def _channel_map_from_records(channels):
    return {ch.name: ch for ch in channels}


def _label_map_from_records(labels):
    return {lb.name: lb for lb in labels}


def _subject_cache_paths(split_cache_dir: str, sid: int) -> Dict[str, str]:
    return {
        "x": os.path.join(split_cache_dir, f"S{sid:05d}_X_subjectnorm.npy"),
        "meta": os.path.join(split_cache_dir, f"S{sid:05d}_meta.npz"),
    }


def _make_subject_cache_dir(
    cache_root: str,
    subjects: Sequence[SubjectRecord],
    sensor_structure: Dict[str, List[str]],
    data_cfg,
) -> Tuple[str, str]:
    sessionwise_norm = bool(getattr(data_cfg, "sessionwise_norm", False))
    session_norm_eps = float(getattr(data_cfg, "session_norm_eps", 1e-6))

    payload = {
        "cache_version": int(CACHE_VERSION),
        "subjects": [_subject_path_signature(s) for s in sorted(subjects, key=lambda x: int(x.subject_id))],
        "sensor_structure": {str(k): list(v) for k, v in sensor_structure.items()},
        "target_hz": float(data_cfg.target_hz),
        "window_sec": float(data_cfg.window_sec),
        "stride_sec": float(data_cfg.stride_sec),
        "lowpass_ma_k": int(getattr(data_cfg, "lowpass_ma_k", 1)),
        "sessionwise_norm": sessionwise_norm,
        "session_norm_eps": session_norm_eps,
        "subject_norm_eps": float(getattr(data_cfg, "subject_norm_eps", 1e-6)),
        "repair_nonfinite": bool(getattr(data_cfg, "repair_nonfinite", True)),
        "max_nonfinite_fraction": float(getattr(data_cfg, "max_nonfinite_fraction", 0.01)),
        "max_nonfinite_run_sec": float(getattr(data_cfg, "max_nonfinite_run_sec", 5.0)),
    }
    key = json.dumps(payload, sort_keys=True)
    sig = hashlib.md5(key.encode("utf-8")).hexdigest()[:12]
    norm_tag = "SESSSUBJNORM" if sessionwise_norm else "SUBJNORM"
    split_cache_dir = os.path.join(
        cache_root,
        f"HZ{float(data_cfg.target_hz):g}_W{float(data_cfg.window_sec):g}_S{float(data_cfg.stride_sec):g}_{norm_tag}_{sig}",
    )
    return split_cache_dir, sig


def _make_subject_cache_manifest(
    *,
    subjects: Sequence[SubjectRecord],
    sensor_structure: Dict[str, List[str]],
    data_cfg,
    channel_names: Sequence[str],
    group_names: Sequence[str],
    label_names: Sequence[str],
    cache_sig: str,
    cached_subject_ids: Sequence[int],
) -> Dict:
    return {
        "cache_version": int(CACHE_VERSION),
        "cache_sig": str(cache_sig),
        "subjects": [_subject_path_signature(s) for s in sorted(subjects, key=lambda x: int(x.subject_id))],
        "cached_subject_ids": list(map(int, sorted(set(cached_subject_ids)))),
        "sensor_structure": {str(k): list(v) for k, v in sensor_structure.items()},
        "channel_names": list(channel_names),
        "group_names": list(group_names),
        "label_names": list(label_names),
        "target_hz": float(data_cfg.target_hz),
        "window_sec": float(data_cfg.window_sec),
        "stride_sec": float(data_cfg.stride_sec),
        "lowpass_ma_k": int(getattr(data_cfg, "lowpass_ma_k", 1)),
        "sessionwise_norm": bool(getattr(data_cfg, "sessionwise_norm", False)),
        "session_norm_eps": float(getattr(data_cfg, "session_norm_eps", 1e-6)),
        "subject_norm_eps": float(getattr(data_cfg, "subject_norm_eps", 1e-6)),
        "repair_nonfinite": bool(getattr(data_cfg, "repair_nonfinite", True)),
        "max_nonfinite_fraction": float(getattr(data_cfg, "max_nonfinite_fraction", 0.01)),
        "max_nonfinite_run_sec": float(getattr(data_cfg, "max_nonfinite_run_sec", 5.0)),
    }


def _subject_cache_manifest_matches_current_request(
    manifest: Dict,
    subjects: Sequence[SubjectRecord],
    sensor_structure: Dict[str, List[str]],
    data_cfg,
) -> bool:
    return (
        int(manifest.get("cache_version", -1)) == int(CACHE_VERSION)
        and manifest.get("subjects") == [_subject_path_signature(s) for s in sorted(subjects, key=lambda x: int(x.subject_id))]
        and manifest.get("sensor_structure") == {str(k): list(v) for k, v in sensor_structure.items()}
        and _safe_float_eq(float(manifest.get("target_hz", -1)), float(data_cfg.target_hz))
        and _safe_float_eq(float(manifest.get("window_sec", -1)), float(data_cfg.window_sec))
        and _safe_float_eq(float(manifest.get("stride_sec", -1)), float(data_cfg.stride_sec))
        and int(manifest.get("lowpass_ma_k", -1)) == int(getattr(data_cfg, "lowpass_ma_k", 1))
        and bool(manifest.get("sessionwise_norm", False)) == bool(getattr(data_cfg, "sessionwise_norm", False))
        and _safe_float_eq(float(manifest.get("session_norm_eps", -1)), float(getattr(data_cfg, "session_norm_eps", 1e-6)))
        and _safe_float_eq(float(manifest.get("subject_norm_eps", -1)), float(getattr(data_cfg, "subject_norm_eps", 1e-6)))
        and bool(manifest.get("repair_nonfinite", True)) == bool(getattr(data_cfg, "repair_nonfinite", True))
        and _safe_float_eq(float(manifest.get("max_nonfinite_fraction", -1)), float(getattr(data_cfg, "max_nonfinite_fraction", 0.01)))
        and _safe_float_eq(float(manifest.get("max_nonfinite_run_sec", -1)), float(getattr(data_cfg, "max_nonfinite_run_sec", 5.0)))
    )


def _subject_cache_complete_from_manifest(
    manifest: Dict,
    split_cache_dir: str,
    subject_ids: Optional[Sequence[int]] = None,
) -> bool:
    cached_subject_ids = list(map(int, manifest.get("cached_subject_ids", [])))
    if not cached_subject_ids:
        return False

    check_ids = cached_subject_ids if subject_ids is None else list(map(int, subject_ids))
    for sid in check_ids:
        if sid not in cached_subject_ids:
            return False
        paths = _subject_cache_paths(split_cache_dir, sid)
        if not (os.path.isfile(paths["x"]) and os.path.isfile(paths["meta"])):
            return False
    return True


def _load_cached_subject_infos(
    split_cache_dir: str,
    ordered_subject_ids: Sequence[int],
    *,
    split_by_subject: Dict[int, str],
) -> List[PreparedSubject]:
    infos: List[PreparedSubject] = []
    for sid in ordered_subject_ids:
        paths = _subject_cache_paths(split_cache_dir, int(sid))
        m = np.load(paths["meta"], allow_pickle=True)
        labels_matrix = np.asarray(m["labels_matrix"], dtype=np.float32)
        if labels_matrix.ndim == 1:
            labels_matrix = labels_matrix[:, None]
        if labels_matrix.size == 0:
            labels_matrix = labels_matrix.reshape(len(m["starts"]), 0)

        session_ids = np.asarray(m["session_ids"], dtype=str) if "session_ids" in m else np.full((len(m["starts"]),), "subject", dtype=object)
        split_name = str(split_by_subject[int(sid)])

        infos.append(
            PreparedSubject(
                subject_id=int(sid),
                split=str(split_name),
                x_path=paths["x"],
                starts=np.asarray(m["starts"], dtype=np.int64),
                labels_matrix=labels_matrix.astype(np.float32, copy=False),
                session_ids=session_ids,
                num_samples=int(m["N_raw"]),
                signal_mu=np.asarray(m["signal_mu"], dtype=np.float32),
                signal_sd=np.asarray(m["signal_sd"], dtype=np.float32),
            )
        )
    return infos


def _stream_channel_stats(x_paths: Sequence[str], eps: float) -> Tuple[np.ndarray, np.ndarray]:
    total_count = 0
    total_sum = None
    total_sumsq = None

    for path in x_paths:
        x = np.load(path, mmap_mode="r")
        x64 = np.asarray(x, dtype=np.float64)

        if not np.isfinite(x64).all():
            raise RuntimeError(f"Non-finite cached values found in {path}")

        if total_sum is None:
            total_sum = np.zeros((x64.shape[1],), dtype=np.float64)
            total_sumsq = np.zeros((x64.shape[1],), dtype=np.float64)
        total_sum += x64.sum(axis=0)
        total_sumsq += np.square(x64).sum(axis=0)
        total_count += int(x64.shape[0])

    if total_count <= 0 or total_sum is None or total_sumsq is None:
        raise RuntimeError("Cannot compute final normalization stats with zero train samples.")

    mu = total_sum / float(total_count)
    var = total_sumsq / float(total_count) - np.square(mu)
    var = np.maximum(var, float(eps) ** 2)
    sd = np.sqrt(var)
    sd = np.where(sd < float(eps), 1.0, sd)

    if not np.isfinite(mu).all() or not np.isfinite(sd).all():
        raise RuntimeError("Final normalization stats contain non-finite values.")

    return mu.astype(np.float32), sd.astype(np.float32)


def _normalize_channelwise(x: np.ndarray, eps: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    signal_mu = x.mean(axis=0).astype(np.float32)
    signal_sd = x.std(axis=0).astype(np.float32)
    signal_sd = np.where(signal_sd < float(eps), 1.0, signal_sd).astype(np.float32)

    if not np.isfinite(signal_mu).all():
        raise ValueError("signal_mu contains non-finite values.")
    if not np.isfinite(signal_sd).all():
        raise ValueError("signal_sd contains non-finite values.")

    x_norm = ((x - signal_mu[None, :]) / signal_sd[None, :]).astype(np.float32)

    if not np.isfinite(x_norm).all():
        raise ValueError("normalized signal contains non-finite values.")

    return x_norm, signal_mu, signal_sd


def _build_session_cache_entry(
    *,
    subject_id: int,
    session_id: str,
    channels,
    labels,
    channel_names: Sequence[str],
    label_specs,
    window_size: int,
    stride_size: int,
    target_hz: float,
    lowpass_ma_k: int,
    repair_nonfinite: bool,
    max_nonfinite_fraction: float,
    max_nonfinite_run_sec: float,
    sessionwise_norm: bool,
    session_norm_eps: float,
):
    _validate_container_has_channels(
        channels,
        channel_names,
        subject_id=int(subject_id),
        session_id=str(session_id),
    )

    channel_map = _channel_map_from_records(channels)
    channel_arrays = {}
    for ch_name in channel_names:
        ch = channel_map[ch_name]
        arr = _load_channel_array(ch.path)
        arr = _repair_nonfinite_1d(
            arr,
            path=str(ch.path),
            subject_id=int(subject_id),
            channel_name=str(ch_name),
            hz=float(ch.hz),
            enabled=bool(repair_nonfinite),
            max_nonfinite_fraction=float(max_nonfinite_fraction),
            max_nonfinite_run_sec=float(max_nonfinite_run_sec),
        )
        arr = resample_to_hz(arr, orig_hz=float(ch.hz), target_hz=float(target_hz))

        if not np.isfinite(arr).all():
            raise ValueError(
                f"Subject {subject_id} session {session_id} channel {ch_name} became non-finite after resampling."
            )

        channel_arrays[ch_name] = arr

    min_len = min(len(channel_arrays[ch]) for ch in channel_names)
    if min_len < int(window_size):
        raise ValueError(f"Too short after resampling: N={min_len} < W={window_size}")

    x = np.stack([np.asarray(channel_arrays[ch][:min_len], dtype=np.float32) for ch in channel_names], axis=1)

    if not np.isfinite(x).all():
        raise ValueError(f"Subject {subject_id} session {session_id}: stacked signal contains non-finite values.")

    if int(lowpass_ma_k) > 1:
        x = moving_average_2d(x, int(lowpass_ma_k))

    if not np.isfinite(x).all():
        raise ValueError(f"Subject {subject_id} session {session_id}: signal contains non-finite values after smoothing.")

    if bool(sessionwise_norm):
        x, _, _ = _normalize_channelwise(x, eps=float(session_norm_eps))

    starts = np.arange(0, min_len - int(window_size) + 1, int(stride_size), dtype=np.int64)
    if starts.size == 0:
        raise ValueError("No valid windows after harmonization.")

    label_map = _label_map_from_records(labels)
    label_cols = []
    for lb in label_specs:
        if lb.name not in label_map:
            label_cols.append(np.full((len(starts),), np.nan, dtype=np.float32))
            continue

        lb_rec = label_map[lb.name]
        arr = _load_label_array(lb_rec.path)
        if np.issubdtype(arr.dtype, np.integer) or str(lb_rec.aggregation).lower() == "mode":
            arr_r = resample_labels_nearest(
                arr,
                orig_hz=float(lb_rec.hz),
                target_hz=float(target_hz),
                target_len=min_len,
            )
        else:
            arr_r = resample_to_hz(arr.astype(np.float32), orig_hz=float(lb_rec.hz), target_hz=float(target_hz))[:min_len]
        arr_r = np.asarray(arr_r[:min_len])
        label_cols.append(_aggregate_window_labels(arr_r, starts, int(window_size), lb_rec.aggregation))

    if label_cols:
        labels_matrix = np.stack(label_cols, axis=1).astype(np.float32)
    else:
        labels_matrix = np.zeros((len(starts), 0), dtype=np.float32)

    return x.astype(np.float32, copy=False), starts.astype(np.int64), labels_matrix, int(min_len)


def _build_subject_cache_entry(
    subj: SubjectRecord,
    channel_names: Sequence[str],
    label_specs,
    window_size: int,
    stride_size: int,
    target_hz: float,
    lowpass_ma_k: int,
    sessionwise_norm: bool,
    session_norm_eps: float,
    subject_norm_eps: float,
    repair_nonfinite: bool,
    max_nonfinite_fraction: float,
    max_nonfinite_run_sec: float,
    verbose: bool = False,
):
    explicit_sessions = bool(getattr(subj, "sessions", []) or [])
    sessions = _subject_sessions(subj)

    x_parts = []
    start_parts = []
    label_parts = []
    session_id_parts = []
    total_len = 0

    for idx, session in enumerate(sessions):
        session_id = str(getattr(session, "session_id", f"session_{idx + 1:02d}"))
        try:
            x_session, starts_session, labels_session, n_raw = _build_session_cache_entry(
                subject_id=int(subj.subject_id),
                session_id=session_id,
                channels=session.channels,
                labels=session.labels,
                channel_names=channel_names,
                label_specs=label_specs,
                window_size=window_size,
                stride_size=stride_size,
                target_hz=target_hz,
                lowpass_ma_k=lowpass_ma_k,
                repair_nonfinite=repair_nonfinite,
                max_nonfinite_fraction=max_nonfinite_fraction,
                max_nonfinite_run_sec=max_nonfinite_run_sec,
                sessionwise_norm=sessionwise_norm,
                session_norm_eps=session_norm_eps,
            )
        except Exception as e:
            if explicit_sessions:
                if verbose:
                    print(f"[SKIP] subject {subj.subject_id} session {session_id}: {e}")
                continue
            raise

        x_parts.append(x_session)
        start_parts.append(starts_session + int(total_len))
        label_parts.append(labels_session)
        session_id_parts.append(np.full((len(starts_session),), str(session_id), dtype=object))
        total_len += int(n_raw)

    if not x_parts:
        raise ValueError(f"Subject {subj.subject_id}: no valid sessions after session-aware preprocessing.")

    x = np.concatenate(x_parts, axis=0).astype(np.float32, copy=False)

    if not np.isfinite(x).all():
        raise ValueError(f"Subject {subj.subject_id}: concatenated signal contains non-finite values.")

    x_subjectnorm, signal_mu, signal_sd = _normalize_channelwise(x, eps=float(subject_norm_eps))

    starts = np.concatenate(start_parts, axis=0) if start_parts else np.zeros((0,), dtype=np.int64)
    if label_parts:
        labels_matrix = np.concatenate(label_parts, axis=0).astype(np.float32, copy=False)
    else:
        labels_matrix = np.zeros((len(starts), 0), dtype=np.float32)
    if session_id_parts:
        session_ids = np.concatenate(session_id_parts, axis=0).astype(str, copy=False)
    else:
        session_ids = np.full((len(starts),), "subject", dtype=object)

    return x_subjectnorm, signal_mu, signal_sd, starts.astype(np.int64), labels_matrix, session_ids, int(total_len)


def prepare_subjects(
    subjects: List[SubjectRecord],
    sensor_structure,
    data_cfg,
    train_subject_ids: Optional[List[int]] = None,
    val_subject_ids: Optional[List[int]] = None,
    test_subject_ids: Optional[List[int]] = None,
    output_dir: Optional[str] = None,
    verbose: bool = True,
) -> PreparedData:
    if not subjects:
        raise ValueError("subjects must be non-empty")

    group_names, channel_names = flatten_sensor_structure(sensor_structure)
    group_to_ch = build_group_to_ch(channel_names, group_names, sensor_structure)
    label_specs = _expected_label_records(subjects)
    label_names = [lb.name for lb in label_specs]

    target_hz = float(data_cfg.target_hz)
    window_sec = float(data_cfg.window_sec)
    stride_sec = float(data_cfg.stride_sec)
    lowpass_ma_k = int(getattr(data_cfg, "lowpass_ma_k", 1))
    sessionwise_norm = bool(getattr(data_cfg, "sessionwise_norm", False))
    session_norm_eps = float(getattr(data_cfg, "session_norm_eps", 1e-6))
    subject_norm_eps = float(getattr(data_cfg, "subject_norm_eps", 1e-6))
    final_norm_eps = float(getattr(data_cfg, "final_norm_eps", 1e-6))
    repair_nonfinite = bool(getattr(data_cfg, "repair_nonfinite", True))
    max_nonfinite_fraction = float(getattr(data_cfg, "max_nonfinite_fraction", 0.01))
    max_nonfinite_run_sec = float(getattr(data_cfg, "max_nonfinite_run_sec", 5.0))
    cache_policy: Literal["update", "read_only", "rebuild"] = str(getattr(data_cfg, "cache_policy", "update"))

    if cache_policy not in {"update", "read_only", "rebuild"}:
        raise ValueError(f"Unsupported cache_policy: {cache_policy}")

    window_size = int(round(window_sec * target_hz))
    stride_size = int(round(stride_sec * target_hz))
    if window_size <= 0 or stride_size <= 0:
        raise ValueError(f"window_size and stride_size must be positive, got {window_size}, {stride_size}")

    subject_by_id = {int(s.subject_id): s for s in subjects}
    all_subject_ids = [int(s.subject_id) for s in subjects]

    if train_subject_ids is None and val_subject_ids is None and test_subject_ids is None:
        train_subject_ids = list(all_subject_ids)
        val_subject_ids = []
        test_subject_ids = []
    else:
        train_subject_ids = list(map(int, train_subject_ids or []))
        val_subject_ids = list(map(int, val_subject_ids or []))
        test_subject_ids = list(map(int, test_subject_ids or []))

    requested_ids = list(dict.fromkeys(train_subject_ids + val_subject_ids + test_subject_ids))
    missing_ids = [sid for sid in requested_ids if sid not in subject_by_id]
    if missing_ids:
        raise ValueError(f"Requested subject ids not found in input subject list: {missing_ids}")

    cache_root = getattr(data_cfg, "cache_dir", None)
    if cache_root is None or str(cache_root).strip() in {"", "None", "null"}:
        cache_root = str(Path(output_dir) / "preprocessed_cache") if output_dir is not None else "./preprocessed_cache"

    if cache_policy in {"update", "rebuild"}:
        os.makedirs(cache_root, exist_ok=True)
    elif not os.path.isdir(cache_root):
        raise FileNotFoundError(f"cache_dir='{cache_root}' does not exist, but cache_policy='read_only'.")

    subject_cache_dir, cache_sig = _make_subject_cache_dir(
        cache_root=str(cache_root),
        subjects=subjects,
        sensor_structure=sensor_structure,
        data_cfg=data_cfg,
    )
    manifest_path = os.path.join(subject_cache_dir, "manifest.json")

    if cache_policy == "rebuild" and os.path.isdir(subject_cache_dir):
        shutil.rmtree(subject_cache_dir)
    os.makedirs(subject_cache_dir, exist_ok=True)

    if verbose:
        print("Using shared subject cache dir:")
        print(subject_cache_dir)

    manifest = None
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r") as f:
            manifest = json.load(f)

        if not _subject_cache_manifest_matches_current_request(
            manifest,
            subjects=subjects,
            sensor_structure=sensor_structure,
            data_cfg=data_cfg,
        ):
            if cache_policy == "read_only":
                raise FileNotFoundError(
                    "Shared subject cache exists but does not match the current preprocessing settings. "
                    "Run once with cache_policy='update' or 'rebuild' to refresh it."
                )
            if verbose:
                print("[CACHE] Existing shared subject cache is incompatible with the current preprocessing settings. Rebuilding it.")
            shutil.rmtree(subject_cache_dir)
            os.makedirs(subject_cache_dir, exist_ok=True)
            manifest = None

    cached_subject_ids: List[int] = []
    if manifest is not None:
        cached_subject_ids = [
            int(sid)
            for sid in manifest.get("cached_subject_ids", [])
            if _subject_cache_complete_from_manifest(manifest, subject_cache_dir, [int(sid)])
        ]
    else:
        manifest = _make_subject_cache_manifest(
            subjects=subjects,
            sensor_structure=sensor_structure,
            data_cfg=data_cfg,
            channel_names=channel_names,
            group_names=group_names,
            label_names=label_names,
            cache_sig=cache_sig,
            cached_subject_ids=[],
        )

    subject_ids_to_build = [sid for sid in requested_ids if sid not in set(cached_subject_ids)]

    if subject_ids_to_build:
        if cache_policy == "read_only":
            raise FileNotFoundError(
                "Requested subject cache entries are missing and cache_policy='read_only'. "
                f"Missing subject ids: {subject_ids_to_build}"
            )

        if verbose:
            print("[BUILD] Building shared subject cache entries for requested subjects...")

        built_subject_ids = []
        for sid in subject_ids_to_build:
            subj = subject_by_id[int(sid)]
            paths = _subject_cache_paths(subject_cache_dir, int(sid))
            try:
                x_subjectnorm, signal_mu, signal_sd, starts, labels_matrix, session_ids, n_raw = _build_subject_cache_entry(
                    subj=subj,
                    channel_names=channel_names,
                    label_specs=label_specs,
                    window_size=window_size,
                    stride_size=stride_size,
                    target_hz=target_hz,
                    lowpass_ma_k=lowpass_ma_k,
                    sessionwise_norm=sessionwise_norm,
                    session_norm_eps=session_norm_eps,
                    subject_norm_eps=subject_norm_eps,
                    repair_nonfinite=repair_nonfinite,
                    max_nonfinite_fraction=max_nonfinite_fraction,
                    max_nonfinite_run_sec=max_nonfinite_run_sec,
                    verbose=verbose,
                )
            except Exception as e:
                if verbose:
                    print(f"[SKIP] subject {sid}: {e}")
                continue

            np.save(paths["x"], x_subjectnorm.astype(np.float32))
            np.savez_compressed(
                paths["meta"],
                split=np.asarray("cached"),
                subject_id=np.int64(int(sid)),
                signal_mu=signal_mu.astype(np.float32),
                signal_sd=signal_sd.astype(np.float32),
                starts=starts.astype(np.int64),
                labels_matrix=labels_matrix.astype(np.float32),
                session_ids=np.asarray(session_ids, dtype=str),
                N_raw=np.int64(int(n_raw)),
            )
            built_subject_ids.append(int(sid))

        cached_subject_ids = sorted(set(cached_subject_ids).union(built_subject_ids))
        manifest = _make_subject_cache_manifest(
            subjects=subjects,
            sensor_structure=sensor_structure,
            data_cfg=data_cfg,
            channel_names=channel_names,
            group_names=group_names,
            label_names=label_names,
            cache_sig=cache_sig,
            cached_subject_ids=cached_subject_ids,
        )
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

        if verbose:
            print("[BUILD] Finished updating shared subject cache.")
            print("Manifest:", manifest_path)
    else:
        if verbose:
            print("[CACHE] Reusing shared harmonized + subject-normalized subjects.")

    available_requested_ids = [sid for sid in requested_ids if sid in set(cached_subject_ids)]

    kept_train_subject_ids = [sid for sid in train_subject_ids if sid in available_requested_ids]
    kept_val_subject_ids = [sid for sid in val_subject_ids if sid in available_requested_ids]
    kept_test_subject_ids = [sid for sid in test_subject_ids if sid in available_requested_ids]

    if len(kept_train_subject_ids) == 0:
        raise RuntimeError("No valid TRAIN subjects after cache/data filtering.")

    ordered_subject_ids = list(dict.fromkeys(kept_train_subject_ids + kept_val_subject_ids + kept_test_subject_ids))
    split_by_subject = {
        **{int(sid): "train" for sid in kept_train_subject_ids},
        **{int(sid): "val" for sid in kept_val_subject_ids},
        **{int(sid): "test" for sid in kept_test_subject_ids},
    }
    cached_subjects = _load_cached_subject_infos(
        subject_cache_dir,
        ordered_subject_ids,
        split_by_subject=split_by_subject,
    )
    subject_info_by_id = {int(subj.subject_id): subj for subj in cached_subjects}

    final_mu, final_sd = _stream_channel_stats(
        [subject_info_by_id[sid].x_path for sid in kept_train_subject_ids],
        eps=final_norm_eps,
    )

    prepared = PreparedData(
        subjects=cached_subjects,
        channel_names=list(manifest.get("channel_names", channel_names)),
        group_names=list(manifest.get("group_names", group_names)),
        group_to_ch=group_to_ch,
        label_names=list(manifest.get("label_names", label_names)),
        num_channels=len(channel_names),
        window_size=int(window_size),
        stride_size=int(stride_size),
        final_mu=final_mu.astype(np.float32),
        final_sd=final_sd.astype(np.float32),
        split_cache_dir=str(subject_cache_dir),
        train_subject_ids=list(map(int, kept_train_subject_ids)),
        val_subject_ids=list(map(int, kept_val_subject_ids)),
        test_subject_ids=list(map(int, kept_test_subject_ids)),
    )

    if verbose:
        print(f"Prepared {len(prepared.subjects)} cached subjects total")
        print("Train subjects:", prepared.train_subject_ids)
        print("Val subjects  :", prepared.val_subject_ids)
        print("Test subjects :", prepared.test_subject_ids)
        print("Cache dir     :", prepared.split_cache_dir)
        print("Final norm    : recomputed from current fold train subjects")

    return prepared
