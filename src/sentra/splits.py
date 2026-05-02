# src/sentra/splits.py

from __future__ import annotations

import random
from typing import List, Dict


def resolve_subject_splits(
    subject_ids: List[int],
    train_subject_ids,
    val_subject_ids,
    test_subject_ids,
    seed: int,
    train_frac: float,
    val_frac: float,
    test_frac: float,
) -> Dict[str, List[int]]:

    subject_ids = list(subject_ids)

    if test_subject_ids is not None:
        test_subject_ids = list(test_subject_ids)
    if train_subject_ids is not None:
        train_subject_ids = list(train_subject_ids)
    if val_subject_ids is not None:
        val_subject_ids = list(val_subject_ids)

    if train_subject_ids is not None or val_subject_ids is not None or test_subject_ids is not None:

        train_subject_ids = train_subject_ids or []
        val_subject_ids = val_subject_ids or []
        test_subject_ids = test_subject_ids or []

        return {
            "train_subject_ids": train_subject_ids,
            "val_subject_ids": val_subject_ids,
            "test_subject_ids": test_subject_ids,
        }

    rng = random.Random(seed)
    shuffled = subject_ids[:]
    rng.shuffle(shuffled)

    n = len(shuffled)

    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_test = n - n_train - n_val

    train_ids = shuffled[:n_train]
    val_ids = shuffled[n_train:n_train + n_val]
    test_ids = shuffled[n_train + n_val:n_train + n_val + n_test]

    return {
        "train_subject_ids": train_ids,
        "val_subject_ids": val_ids,
        "test_subject_ids": test_ids,
    }
