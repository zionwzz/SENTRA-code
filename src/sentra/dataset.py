from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class WindowedMeta:
    subj_idx: np.ndarray
    subject_id: np.ndarray
    start_idx: np.ndarray
    session_id: np.ndarray
    labels_matrix: np.ndarray


class WindowDataset(Dataset):
    def __init__(self, meta: Dict, prepared, device=None):
        self.subj_idx = np.asarray(meta["subj_idx"], dtype=np.int64)
        self.subject_id = np.asarray(meta["subject_id"], dtype=np.int64)
        self.start_idx = np.asarray(meta["start_idx"], dtype=np.int64)
        self.session_id = np.asarray(meta["session_id"], dtype=str) if "session_id" in meta else np.full((len(self.subj_idx),), "subject", dtype=object)
        self.labels_matrix = np.asarray(meta["labels_matrix"], dtype=np.float32)
        if self.labels_matrix.ndim == 1:
            self.labels_matrix = self.labels_matrix[:, None]
        if self.labels_matrix.size == 0:
            self.labels_matrix = self.labels_matrix.reshape(len(self.subj_idx), 0)

        self.prepared = prepared
        self.window_size = int(prepared.window_size)
        self.final_mu = np.asarray(prepared.final_mu, dtype=np.float32)
        self.final_sd = np.asarray(prepared.final_sd, dtype=np.float32)
        self._subject_arrays: Dict[int, np.ndarray] = {}
        self.device = device

        if not np.isfinite(self.final_mu).all():
            raise RuntimeError("prepared.final_mu contains non-finite values")
        if not np.isfinite(self.final_sd).all():
            raise RuntimeError("prepared.final_sd contains non-finite values")
        if np.any(self.final_sd <= 0):
            raise RuntimeError("prepared.final_sd must be strictly positive")

    def __len__(self):
        return int(self.subj_idx.shape[0])

    def _subject_array(self, subj_idx: int) -> np.ndarray:
        subj_idx = int(subj_idx)
        if subj_idx not in self._subject_arrays:
            arr = np.load(self.prepared.subjects[subj_idx].x_path, mmap_mode="r")
            self._subject_arrays[subj_idx] = arr
        return self._subject_arrays[subj_idx]

    def __getitem__(self, idx):
        subj_idx = int(self.subj_idx[idx])
        start_idx = int(self.start_idx[idx])
        stop_idx = start_idx + self.window_size

        x = np.asarray(self._subject_array(subj_idx)[start_idx:stop_idx], dtype=np.float32)

        if not np.isfinite(x).all():
            raise RuntimeError(
                f"Non-finite raw window: subject_id={int(self.subject_id[idx])}, start_idx={start_idx}"
            )

        x = (x - self.final_mu[None, :]) / self.final_sd[None, :]

        if not np.isfinite(x).all():
            raise RuntimeError(
                f"Non-finite normalized window: subject_id={int(self.subject_id[idx])}, start_idx={start_idx}"
            )

        x = np.ascontiguousarray(x.T, dtype=np.float32)

        return {
            "x": torch.from_numpy(x),
            "subject_id": torch.tensor(int(self.subject_id[idx]), dtype=torch.int64),
            "start_idx": torch.tensor(start_idx, dtype=torch.int64),
            "session_id": str(self.session_id[idx]),
            "labels": torch.from_numpy(np.asarray(self.labels_matrix[idx], dtype=np.float32)),
        }


def concat_meta(meta_a: Dict, meta_b: Dict) -> Dict:
    if meta_a["subj_idx"].shape[0] == 0:
        return {k: v.copy() for k, v in meta_b.items()}
    if meta_b["subj_idx"].shape[0] == 0:
        return {k: v.copy() for k, v in meta_a.items()}

    return {
        "subj_idx": np.concatenate([meta_a["subj_idx"], meta_b["subj_idx"]], axis=0),
        "subject_id": np.concatenate([meta_a["subject_id"], meta_b["subject_id"]], axis=0),
        "start_idx": np.concatenate([meta_a["start_idx"], meta_b["start_idx"]], axis=0),
        "session_id": np.concatenate([meta_a["session_id"], meta_b["session_id"]], axis=0),
        "labels_matrix": np.concatenate([meta_a["labels_matrix"], meta_b["labels_matrix"]], axis=0),
    }


def stack_meta_from_subjects(prepared, subject_ids: List[int]) -> Dict:
    subject_ids = {int(sid) for sid in subject_ids}

    subj_idx_parts = []
    sid_parts = []
    start_parts = []
    session_parts = []
    label_parts = []

    for subj_idx, subj in enumerate(prepared.subjects):
        if int(subj.subject_id) not in subject_ids:
            continue

        n = int(subj.starts.shape[0])
        if n == 0:
            continue

        subj_idx_parts.append(np.full((n,), subj_idx, dtype=np.int64))
        sid_parts.append(np.full((n,), int(subj.subject_id), dtype=np.int64))
        start_parts.append(np.asarray(subj.starts, dtype=np.int64))
        subj_session_ids = np.asarray(getattr(subj, "session_ids", np.full((n,), "subject", dtype=object)), dtype=str)
        if subj_session_ids.shape[0] != n:
            raise ValueError(
                f"Prepared subject {int(subj.subject_id)} has {subj_session_ids.shape[0]} session ids for {n} windows."
            )
        session_parts.append(subj_session_ids)
        label_parts.append(np.asarray(subj.labels_matrix, dtype=np.float32))

    if not subj_idx_parts:
        return {
            "subj_idx": np.zeros((0,), dtype=np.int64),
            "subject_id": np.zeros((0,), dtype=np.int64),
            "start_idx": np.zeros((0,), dtype=np.int64),
            "session_id": np.asarray([], dtype=object),
            "labels_matrix": np.zeros((0, len(prepared.label_names)), dtype=np.float32),
        }

    return {
        "subj_idx": np.concatenate(subj_idx_parts, axis=0),
        "subject_id": np.concatenate(sid_parts, axis=0),
        "start_idx": np.concatenate(start_parts, axis=0),
        "session_id": np.concatenate(session_parts, axis=0),
        "labels_matrix": np.concatenate(label_parts, axis=0),
    }


def make_loaders(
    train_meta,
    val_meta,
    test_meta,
    trainval_meta,
    prepared,
    training_cfg,
    device,
    loader_seed: int | None = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    train_ds = WindowDataset(train_meta, prepared=prepared, device=device)
    val_ds = WindowDataset(val_meta, prepared=prepared, device=device)
    test_ds = WindowDataset(test_meta, prepared=prepared, device=device)
    trainval_ds = WindowDataset(trainval_meta, prepared=prepared, device=device)

    num_workers = int(training_cfg.num_workers)
    pin_memory = bool(getattr(device, "type", str(device)) == "cuda")
    persistent_workers = num_workers > 0

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
    }

    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2

    train_generator = None
    trainval_generator = None
    if loader_seed is not None:
        train_generator = torch.Generator()
        train_generator.manual_seed(int(loader_seed))

        trainval_generator = torch.Generator()
        trainval_generator.manual_seed(int(loader_seed) + 1)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(training_cfg.batch_train),
        shuffle=True,
        generator=train_generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(training_cfg.batch_eval),
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(training_cfg.batch_eval),
        shuffle=False,
        **loader_kwargs,
    )
    trainval_loader = DataLoader(
        trainval_ds,
        batch_size=int(training_cfg.batch_train),
        shuffle=True,
        generator=trainval_generator,
        **loader_kwargs,
    )

    return train_loader, val_loader, test_loader, trainval_loader
