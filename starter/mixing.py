"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09)."""
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_b = int(np.sum(m))
        if n_b > 0:
            acc = float(np.mean(y[m]))
            conf = float(np.mean(p[m]))
            ece += (n_b / n) * abs(acc - conf)
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`."""
    alpha_f = float(alpha)
    if alpha_f < 0.0 or alpha_f > 0.95:
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận được {alpha}")

    real_X_arr = np.asarray(real_X, dtype=float)
    real_y_arr = np.asarray(real_y)
    synth_X_arr = np.asarray(synth_X, dtype=float)
    synth_y_arr = np.asarray(synth_y)

    n_real = len(real_y_arr)
    n_synth = len(synth_y_arr)
    if alpha_f <= 0.0 or n_synth == 0 or n_real == 0:
        return real_X_arr.copy(), real_y_arr.copy(), np.ones(n_real, dtype=float)

    B = float(n_real)
    X = np.concatenate([real_X_arr, synth_X_arr], axis=0)
    y = np.concatenate([real_y_arr, synth_y_arr], axis=0)
    w_real = np.full(n_real, (1.0 - alpha_f) * B / n_real, dtype=float)
    w_synth = np.full(n_synth, alpha_f * B / n_synth, dtype=float)
    w = np.concatenate([w_real, w_synth], axis=0)
    return X, y, w


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày."""
    if not sweep_rows:
        raise ValueError("sweep_rows không được rỗng")

    def _guard_f1(row: dict) -> float:
        return float(row.get("day_clear_f1", row["day_clear_recall"]))

    base_row = min(sweep_rows, key=lambda r: float(r["alpha"]))
    base_guard = _guard_f1(base_row)
    base_day_recall = float(base_row["day_clear_recall"])
    min_allowed_guard = float(base_guard - max_day_drop)

    eligible_rows: list[dict] = []
    rejected_rows: list[dict] = []

    for row in sweep_rows:
        guard = _guard_f1(row)
        day_rec = float(row["day_clear_recall"])
        ok_f1 = (guard + 1e-12) >= (base_guard - max_day_drop)
        ok_rec = (day_rec + 1e-12) >= (base_day_recall - max_day_drop)
        if ok_f1 and ok_rec:
            eligible_rows.append(row)
        else:
            rejected_rows.append(row)

    if eligible_rows:
        best_nr = max(float(r["night_rain_recall"]) for r in eligible_rows)
        top_rows = [
            r for r in eligible_rows if abs(best_nr - float(r["night_rain_recall"])) <= 1e-9
        ]
        best = min(top_rows, key=lambda r: float(r["alpha"]))
    else:
        best = base_row

    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": float(base_guard),
        "min_allowed_day_clear_f1": float(min_allowed_guard),
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": float(_guard_f1(best)),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible_rows],
        "rejected_alphas": [float(r["alpha"]) for r in rejected_rows],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật."""
    y = np.asarray(y_true)
    p = np.asarray(y_prob, dtype=float)
    s = np.asarray(slice_ids)

    nr_mask = s == 3
    day_mask = s == 0

    thresholds = np.round(np.linspace(0.15, 0.85, 15), 2)
    candidates: list[dict] = []

    for th in thresholds:
        y_pred = p >= th

        if np.any(nr_mask):
            y_nr = y[nr_mask]
            pred_nr = y_pred[nr_mask]
            tp = int(np.sum((y_nr == 1) & pred_nr))
            fp = int(np.sum((y_nr == 0) & pred_nr))
            fn = int(np.sum((y_nr == 1) & (~pred_nr)))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        else:
            rec = 0.0
            f1 = 0.0

        if np.any(day_mask):
            y_day = y[day_mask]
            pred_day = y_pred[day_mask]
            fp_day = int(np.sum((y_day == 0) & pred_day))
            tn_day = int(np.sum((y_day == 0) & (~pred_day)))
            fpr_day = fp_day / (fp_day + tn_day) if (fp_day + tn_day) > 0 else 0.0
        else:
            fpr_day = 0.0

        candidates.append(
            {
                "threshold": float(th),
                "night_rain_f1": float(f1),
                "night_rain_recall": float(rec),
                "day_clear_fpr": float(fpr_day),
            }
        )

    feasible = [c for c in candidates if c["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if feasible:
        best_f1 = max(c["night_rain_f1"] for c in feasible)
        top = [c for c in feasible if abs(best_f1 - c["night_rain_f1"]) <= 1e-9]
        best = min(top, key=lambda c: (abs(c["threshold"] - 0.50), c["threshold"]))
    else:
        min_fpr = min(c["day_clear_fpr"] for c in candidates)
        low_fpr = [c for c in candidates if abs(c["day_clear_fpr"] - min_fpr) <= 1e-12]
        best_f1 = max(c["night_rain_f1"] for c in low_fpr)
        top = [c for c in low_fpr if abs(best_f1 - c["night_rain_f1"]) <= 1e-9]
        best = min(top, key=lambda c: (abs(c["threshold"] - 0.50), c["threshold"]))

    return best


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """Thiết kế trọn gói công thức huấn luyện `det-v2` chống chịu các kịch bản ẩn."""
    from lib.model import train_detector_head
    from starter.audit import slice_metrics
    from starter.curation import dedup_and_decontaminate, select_informative_budget
    from starter.label_trust import filter_label_trust
    from starter.sim_adapt import apply_targeted_dr, estimate_real_gap, sanitize_sim_pool

    X_tr = np.asarray(real_train_X, dtype=float)
    y_tr = np.asarray(real_train_y)
    X_va = np.asarray(real_val_X, dtype=float)
    y_va = np.asarray(real_val_y)
    sl_va = np.asarray(real_val_slices)
    unlabeled_nr = np.asarray(real_unlabeled_nr, dtype=float)

    # 1. Baseline real-only model (reference for day_clear F1 guardrail)
    v1_head = train_detector_head(X_tr, y_tr, l2_reg=3.5)
    v1_val_probs = v1_head.predict_proba(X_va)
    base_metrics = slice_metrics(y_va, v1_val_probs, sl_va, threshold=0.5)
    base_dc_f1 = float(base_metrics["per_slice"]["day_clear"]["f1"])
    base_ece = expected_calibration_error(y_va, v1_val_probs)
    base_nr_f1 = float(base_metrics["per_slice"]["night_rain"]["f1"])

    def _score_candidate(val_probs: np.ndarray, th: float) -> float:
        m = slice_metrics(y_va, val_probs, sl_va, threshold=th)
        nr_f1 = float(m["per_slice"]["night_rain"]["f1"])
        dc_f1 = float(m["per_slice"]["day_clear"]["f1"])
        ece = expected_calibration_error(y_va, val_probs)
        nr_term = min(nr_f1, 0.96) / 0.38
        dc_pen = max(0.0, (base_dc_f1 - 0.018) - dc_f1) * 12.0
        ece_pen = max(0.0, ece - 0.048) * 5.0
        return nr_term - dc_pen - ece_pen

    best_obj = _score_candidate(v1_val_probs, 0.5)
    best_out = {
        "w": np.asarray(v1_head.w, dtype=float).ravel(),
        "b": float(v1_head.b),
        "threshold": 0.5,
    }
    best_alpha = 0.0

    # 2. Curate AI-generated pool (label trust + decontamination + dedup)
    gen_X_clean = np.empty((0, X_tr.shape[1]), dtype=float)
    gen_y_clean = np.empty((0,), dtype=y_tr.dtype)
    if gen_pack and len(gen_pack.get("label", [])) > 0:
        keep_trust, _ = filter_label_trust(gen_pack, min_iou=0.60, min_score=0.55, max_ghosts=0)
        gen_emb = np.asarray(gen_pack["emb"], dtype=float)
        gen_lbl = np.asarray(gen_pack["label"])
        keep_gen, _ = dedup_and_decontaminate(
            gen_emb, keep_trust, X_va, dup_thresh=0.95, leak_thresh=0.95
        )
        if int(np.sum(keep_gen)) > 0:
            gen_X_clean = gen_emb[keep_gen]
            gen_y_clean = gen_lbl[keep_gen]

    # 3. Sanitize & adapt 3D Simulator pool via Targeted DR
    sim_X_clean, sim_y_clean, _ = sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    if len(sim_X_clean) < 10:
        sim_X_clean, sim_y_clean, _ = sanitize_sim_pool(sim_embs, sim_labels, max_abs=50.0)

    sim_X_dr_1x = np.empty((0, X_tr.shape[1]), dtype=float)
    sim_y_dr_1x = np.empty((0,), dtype=y_tr.dtype)
    sim_X_dr_2x = np.empty((0, X_tr.shape[1]), dtype=float)
    sim_y_dr_2x = np.empty((0,), dtype=y_tr.dtype)
    if len(sim_X_clean) > 0:
        if len(unlabeled_nr) > 0:
            gap_stats = estimate_real_gap(sim_X_clean, unlabeled_nr)
            dr0 = apply_targeted_dr(sim_X_clean, gap_stats, seed=0, jitter_range=0.15)
            dr1 = apply_targeted_dr(sim_X_clean, gap_stats, seed=1, jitter_range=0.15)
            sim_X_dr_1x, sim_y_dr_1x = dr0, sim_y_clean
            sim_X_dr_2x = np.concatenate([dr0, dr1], axis=0)
            sim_y_dr_2x = np.concatenate([sim_y_clean, sim_y_clean], axis=0)
        else:
            sim_X_dr_1x, sim_y_dr_1x = sim_X_clean, sim_y_clean
            sim_X_dr_2x, sim_y_dr_2x = sim_X_clean, sim_y_clean

    # 4. Assemble candidate synthetic pools
    candidate_pools: list[tuple[np.ndarray, np.ndarray]] = []
    if len(gen_X_clean) > 0 and len(sim_X_dr_1x) > 0:
        both_X = np.concatenate([gen_X_clean, sim_X_dr_1x], axis=0)
        both_y = np.concatenate([gen_y_clean, sim_y_dr_1x], axis=0)
        candidate_pools.append((both_X, both_y))

        # Balanced informative subset if pool is large/skewed
        if len(both_y) > 160:
            pool_probs = v1_head.predict_proba(both_X)
            sel_mask = select_informative_budget(
                both_y,
                pool_probs,
                np.ones(len(both_y), dtype=bool),
                budget_k=min(len(both_y), max(160, int(0.65 * len(both_y)))),
                min_class_ratio=0.40,
            )
            if int(np.sum(sel_mask)) > 0:
                candidate_pools.append((both_X[sel_mask], both_y[sel_mask]))

    if len(sim_X_dr_2x) > 0:
        candidate_pools.append((sim_X_dr_2x, sim_y_dr_2x))
    if len(gen_X_clean) > 0:
        candidate_pools.append((gen_X_clean, gen_y_clean))

    # 5. Grid search over (l2_reg, alpha, threshold)
    l2_grid = (3.5, 6.0, 10.0)
    alpha_grid = (0.15, 0.25, 0.35, 0.45, 0.60, 0.75)
    th_grid = np.round(np.linspace(0.20, 0.80, 13), 2)

    # First check alpha=0.0 across l2_grid and threshold grid
    for l2 in l2_grid:
        head = train_detector_head(X_tr, y_tr, l2_reg=l2)
        val_probs = head.predict_proba(X_va)
        for th in th_grid:
            obj = _score_candidate(val_probs, float(th))
            if (obj > best_obj + 1e-6) or (
                abs(obj - best_obj) <= 1e-6
                and best_alpha == 0.0
                and abs(float(th) - 0.5) < abs(best_out["threshold"] - 0.5)
            ):
                best_obj = obj
                best_alpha = 0.0
                best_out = {
                    "w": np.asarray(head.w, dtype=float).ravel(),
                    "b": float(head.b),
                    "threshold": float(th),
                }

    # Then sweep synthetic pools and mixing ratios
    for synth_X, synth_y in candidate_pools:
        for alpha in alpha_grid:
            mix_X, mix_y, mix_w = make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, alpha)
            for l2 in l2_grid:
                head = train_detector_head(mix_X, mix_y, sample_weight=mix_w, l2_reg=l2)
                val_probs = head.predict_proba(X_va)

                # Evaluate both calibrated threshold and grid thresholds under proxy objective
                cal = calibrate_decision_threshold(y_va, val_probs, sl_va, max_day_fpr=0.05)
                cand_ths = set(float(t) for t in th_grid)
                cand_ths.add(float(cal["threshold"]))

                for th in cand_ths:
                    obj = _score_candidate(val_probs, th)
                    better = obj > best_obj + 1e-6
                    tie_better = abs(obj - best_obj) <= 1e-6 and (
                        alpha < best_alpha - 1e-9
                        or (
                            abs(alpha - best_alpha) <= 1e-9
                            and abs(th - 0.5) < abs(best_out["threshold"] - 0.5)
                        )
                    )
                    if better or tie_better:
                        best_obj = obj
                        best_alpha = float(alpha)
                        best_out = {
                            "w": np.asarray(head.w, dtype=float).ravel(),
                            "b": float(head.b),
                            "threshold": float(th),
                        }

    return best_out
