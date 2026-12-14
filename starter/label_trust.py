"""CP2 · Cổng kiểm chứng độ tin cậy nhãn của dữ liệu AI sinh (Label Trust Filter)."""
from __future__ import annotations

import numpy as np


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Tính diện tích của mảng N hộp giới hạn [x1, y1, x2, y2].

    Hộp suy biến hoặc không hợp lệ (x2 <= x1 hoặc y2 <= y1, ví dụ [-1, -1, -1, -1]) phải có diện tích bằng 0.0.
    """
    boxes = np.asarray(boxes, dtype=float)
    w = np.maximum(0.0, boxes[:, 2] - boxes[:, 0])
    h = np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return w * h


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính IoU (Intersection over Union) từng cặp giữa hai mảng hộp cùng kích thước (N, 4)."""
    boxes_a = np.asarray(boxes_a, dtype=float)
    boxes_b = np.asarray(boxes_b, dtype=float)

    area_a = box_area(boxes_a)
    area_b = box_area(boxes_b)

    inter_x1 = np.maximum(boxes_a[:, 0], boxes_b[:, 0])
    inter_y1 = np.maximum(boxes_a[:, 1], boxes_b[:, 1])
    inter_x2 = np.minimum(boxes_a[:, 2], boxes_b[:, 2])
    inter_y2 = np.minimum(boxes_a[:, 3], boxes_b[:, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union_area = area_a + area_b - inter_area
    valid = (area_a > 0.0) & (area_b > 0.0) & (union_area > 0.0)

    iou = np.zeros(len(boxes_a), dtype=float)
    np.divide(inter_area, union_area, out=iou, where=valid)
    return iou


def filter_label_trust(
    gen_pack: dict,
    min_iou: float = 0.60,
    min_score: float = 0.55,
    max_ghosts: int = 0,
) -> tuple[np.ndarray, dict]:
    """Lọc mẫu AI sinh bị lỗi nhãn bằng detector độc lập (verifier)."""
    verifier_scores = np.asarray(gen_pack["verifier_scores"], dtype=float)
    verifier_boxes = np.asarray(gen_pack["verifier_boxes"], dtype=float)
    prompt_boxes = np.asarray(gen_pack["prompt_boxes"], dtype=float)
    ghost_count = np.asarray(gen_pack["ghost_count"])

    total = int(len(verifier_scores))
    verifier_areas = box_area(verifier_boxes)
    ious = box_iou(prompt_boxes, verifier_boxes)

    missing_mask = (verifier_scores < min_score) | (verifier_areas <= 0.0)
    low_iou_mask = (~missing_mask) & (ious < min_iou)
    ghost_mask = (~missing_mask) & (~low_iou_mask) & (ghost_count > max_ghosts)

    keep_mask = ~(missing_mask | low_iou_mask | ghost_mask)

    kept = int(np.sum(keep_mask))
    report = {
        "total": total,
        "kept": kept,
        "retention_rate": float(kept / total) if total > 0 else 0.0,
        "dropped_missing": int(np.sum(missing_mask)),
        "dropped_low_iou": int(np.sum(low_iou_mask)),
        "dropped_ghost": int(np.sum(ghost_mask)),
    }
    return keep_mask, report


def audit_filter_quality(
    keep_mask: np.ndarray,
    audit_mask: np.ndarray,
    audit_is_clean: np.ndarray,
) -> dict:
    """Đo chất lượng cổng lọc trên tập con đã kiểm tay (human audit subset — Slide 75)."""
    keep_arr = np.asarray(keep_mask, dtype=bool)
    audit_arr = np.asarray(audit_mask, dtype=bool)
    is_clean = np.asarray(audit_is_clean) == 1

    kept_audit = keep_arr[audit_arr]
    kept_in_audit = int(np.sum(kept_audit))

    if kept_in_audit > 0:
        clean_precision_kept = float(np.sum(kept_audit & is_clean) / kept_in_audit)
        residual_noise_rate = float(1.0 - clean_precision_kept)
    else:
        clean_precision_kept = 0.0
        residual_noise_rate = 0.0

    is_dirty = ~is_clean
    n_dirty = int(np.sum(is_dirty))
    if n_dirty > 0:
        dirty_rejection_recall = float(np.sum((~kept_audit) & is_dirty) / n_dirty)
    else:
        dirty_rejection_recall = 1.0

    return {
        "kept_in_audit": kept_in_audit,
        "clean_precision_kept": clean_precision_kept,
        "dirty_rejection_recall": dirty_rejection_recall,
        "residual_noise_rate": residual_noise_rate,
    }
