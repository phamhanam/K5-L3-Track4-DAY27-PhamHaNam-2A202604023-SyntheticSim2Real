"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math
import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)

    A_norms = np.maximum(np.linalg.norm(A_arr, axis=1, keepdims=True), 1e-12)
    B_norms = np.maximum(np.linalg.norm(B_arr, axis=1, keepdims=True), 1e-12)

    return (A_arr / A_norms) @ (B_arr / B_norms).T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup)."""
    embs_arr = np.asarray(embs, dtype=float)
    cand_mask = np.asarray(candidate_mask, dtype=bool)
    val_arr = np.asarray(val_embs, dtype=float)

    n = len(embs_arr)
    cand_indices = np.flatnonzero(cand_mask)
    candidates_in = int(len(cand_indices))

    if candidates_in > 0 and len(val_arr) > 0:
        sim_to_val = cosine_sim_matrix(embs_arr[cand_indices], val_arr)
        is_leak = np.max(sim_to_val, axis=1) >= leak_thresh
    else:
        is_leak = np.zeros(candidates_in, dtype=bool)

    dropped_val_leak = int(np.sum(is_leak))
    remaining_indices = cand_indices[~is_leak]

    norms = np.maximum(np.linalg.norm(embs_arr, axis=1, keepdims=True), 1e-12)
    unit_embs = embs_arr / norms

    kept_vecs = np.empty((len(remaining_indices), embs_arr.shape[1]), dtype=float)
    kept_indices: list[int] = []
    n_kept = 0
    dropped_duplicate = 0

    for idx in remaining_indices:
        vec = unit_embs[idx]
        if n_kept > 0 and np.any((kept_vecs[:n_kept] @ vec) >= dup_thresh):
            dropped_duplicate += 1
        else:
            kept_vecs[n_kept] = vec
            n_kept += 1
            kept_indices.append(int(idx))

    final_keep_mask = np.zeros(n, dtype=bool)
    if kept_indices:
        final_keep_mask[kept_indices] = True

    stats = {
        "candidates_in": candidates_in,
        "dropped_val_leak": dropped_val_leak,
        "dropped_duplicate": dropped_duplicate,
        "kept_final": int(len(kept_indices)),
    }
    return final_keep_mask, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm."""
    w = np.asarray(weights, dtype=float)
    if w.size == 0:
        return 0.0

    sum_w = float(np.sum(w))
    if sum_w <= 0.0:
        return 0.0

    sum_w2 = float(np.sum(w * w))
    if sum_w2 <= 0.0:
        return 0.0

    return float((sum_w ** 2) / sum_w2)


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`."""
    labels_arr = np.asarray(labels)
    probs_arr = np.asarray(v1_probs, dtype=float)
    keep_arr = np.asarray(keep_mask, dtype=bool)

    n = len(labels_arr)
    selected_mask = np.zeros(n, dtype=bool)
    if budget_k <= 0:
        return selected_mask

    cand_indices = np.flatnonzero(keep_arr)
    if len(cand_indices) <= budget_k:
        selected_mask[cand_indices] = True
        return selected_mask

    u = 1.0 - np.abs(2.0 * probs_arr - 1.0)

    pos_indices = cand_indices[labels_arr[cand_indices] == 1]
    neg_indices = cand_indices[labels_arr[cand_indices] == 0]

    pos_sorted = pos_indices[np.lexsort((pos_indices, -u[pos_indices]))] if len(pos_indices) > 0 else pos_indices
    neg_sorted = neg_indices[np.lexsort((neg_indices, -u[neg_indices]))] if len(neg_indices) > 0 else neg_indices

    q = int(math.floor(budget_k * min_class_ratio))
    pos_take = pos_sorted[:q]
    neg_take = neg_sorted[: min(q, budget_k - len(pos_take))]

    if len(pos_take) > 0:
        selected_mask[pos_take] = True
    if len(neg_take) > 0:
        selected_mask[neg_take] = True

    rem = budget_k - int(np.sum(selected_mask))
    if rem > 0:
        rem_indices = np.flatnonzero(keep_arr & (~selected_mask))
        if len(rem_indices) > 0:
            rem_sorted = rem_indices[np.lexsort((rem_indices, -u[rem_indices]))]
            selected_mask[rem_sorted[:rem]] = True

    return selected_mask
