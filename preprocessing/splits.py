"""Leakage-safe splits: LOPO (subject-independent) or recording-wise patient-specific."""
import numpy as np


def subjects(store) -> list:
    return sorted(set(store.patients))


def lopo_split(store, test_subject: str, n_val: int, seed: int):
    subs = subjects(store)
    if test_subject not in subs:
        raise ValueError(f"unknown subject {test_subject}; available {subs}")
    rest = [s for s in subs if s != test_subject]
    if len(rest) < 2:
        raise ValueError("need at least 3 subjects for train/val/test")
    with_sz = [s for s in rest if store.labels[store.patients == s].sum() > 0]
    if len(with_sz) < 2:
        raise ValueError("need 2+ non-test subjects with seizures")
    rng = np.random.default_rng(seed + subs.index(test_subject))
    n_val = max(1, min(n_val, len(with_sz) - 1))
    val = set(rng.choice(with_sz, n_val, replace=False).tolist())
    train = [s for s in rest if s not in val]
    pick = lambda group: np.flatnonzero(np.isin(store.patients, list(group)))
    return pick(train), pick(val), pick([test_subject])


def patient_specific_split(store, patient: str, seed: int):
    """Whole recordings go to one side; seizure and seizure-free recordings dealt separately."""
    ids = [i for i, r in enumerate(store.records) if r["patient"] == patient]
    sz = [i for i in ids if store.records[i]["events"]]
    if len(sz) < 3:
        raise ValueError(f"{patient}: needs 3+ seizure recordings, found {len(sz)}")
    rng = np.random.default_rng(seed)
    parts = [[], [], []]
    for group in (sz, [i for i in ids if i not in sz]):
        group = list(rng.permutation(group))
        n = len(group)
        a = max(1, round(0.6 * n)) if n else 0
        b = max(1, round(0.2 * n)) if n else 0
        if n >= 3:
            a = min(a, n - 2)
            b = min(b, n - a - 1)
        parts[0] += group[:a]
        parts[1] += group[a:a + b]
        parts[2] += group[a + b:]
    return tuple(np.flatnonzero(np.isin(store.record_ids, p)) for p in parts)


def assert_disjoint(store, train, val, test, mode: str) -> None:
    key = store.patients if mode == "lopo" else store.record_ids
    a, b, c = (set(key[i].tolist()) for i in (train, val, test))
    if a & b or a & c or b & c:
        raise AssertionError("data leakage between splits")
