"""CP1 · Kiểm toán hiệu năng theo lát cắt (slice) và chống rò rỉ cảnh video (scene leakage)."""
from __future__ import annotations

import numpy as np
from lib.io import SLICE_NAMES


def optimism_gap(honest_recall: float, leaky_recall: float) -> float:
    """Độ thổi phồng điểm kiểm định khi chia tập sai theo khung thay vì theo cảnh.

    Giá trị dương nghĩa là bản chia sai theo khung (leaky) đang báo điểm ảo cao hơn thực tế.
    Ví dụ: honest_recall = 0.42, leaky_recall = 0.68 -> trả về +0.26.
    """
    return float(leaky_recall) - float(honest_recall)


def _binary_prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "count": int(len(y_true))}


def slice_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    slice_ids: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Tính precision, recall, f1 trên toàn tập và riêng cho từng lát cắt trong SLICE_NAMES."""
    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score)
    slice_ids_arr = np.asarray(slice_ids)

    y_pred = (y_score_arr >= threshold).astype(np.int64)
    overall = _binary_prf(y_true_arr, y_pred)

    per_slice: dict[str, dict] = {}
    non_empty_recalls: list[float] = []

    for sid, name in enumerate(SLICE_NAMES):
        mask = slice_ids_arr == sid
        if not np.any(mask):
            per_slice[name] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "count": 0}
        else:
            metrics = _binary_prf(y_true_arr[mask], y_pred[mask])
            per_slice[name] = metrics
            non_empty_recalls.append(metrics["recall"])

    macro_recall = float(np.mean(non_empty_recalls)) if non_empty_recalls else 0.0

    return {
        "overall": overall,
        "per_slice": per_slice,
        "macro_recall": macro_recall,
    }


def check_scene_leakage(train_scenes: np.ndarray, val_scenes: np.ndarray) -> dict:
    """Kiểm tra rò rỉ cảnh video (scene_id xuất hiện ở cả tập huấn luyện và tập kiểm định)."""
    train_arr = np.asarray(train_scenes)
    val_arr = np.asarray(val_scenes)

    shared_scenes = np.intersect1d(train_arr, val_arr)
    shared_scene_count = int(len(shared_scenes))

    leaked_val_frames = int(np.sum(np.isin(val_arr, shared_scenes)))
    leaked_val_ratio = float(leaked_val_frames / len(val_arr)) if len(val_arr) > 0 else 0.0
    has_leakage = bool(shared_scene_count > 0)

    return {
        "shared_scene_count": shared_scene_count,
        "leaked_val_frames": leaked_val_frames,
        "leaked_val_ratio": leaked_val_ratio,
        "has_leakage": has_leakage,
    }


def group_scene_split(scene_ids: np.ndarray, val_ratio: float = 0.25, seed: int = 0) -> np.ndarray:
    """Chia tập kiểm định theo đơn vị cảnh (scene_id) sao cho không cảnh nào bị xẻ đôi."""
    scene_arr = np.asarray(scene_ids)
    unique_scenes = np.unique(scene_arr)
    n_scenes = len(unique_scenes)

    if n_scenes == 0:
        return np.zeros(len(scene_arr), dtype=bool)

    rng = np.random.default_rng(seed)
    shuffled_scenes = rng.permutation(unique_scenes)

    if n_scenes == 1:
        n_val = 1
    else:
        n_val = max(1, int(round(n_scenes * val_ratio)))
        n_val = min(n_val, n_scenes - 1)

    val_scenes = shuffled_scenes[:n_val]
    return np.isin(scene_arr, val_scenes)
