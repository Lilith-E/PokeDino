"""End-to-end visual & numeric inspection of the current pipeline on real captures.

Pipeline inspected (hardcoded rounded_rect_mask, no extra object segmentator):
  Stage 1: QuickRejectRaw
  Stage 2: YOLO11l-OBB Heavy (Adaptive TTA)
  Stage 3: 4-Corner Heatmap Regressor (obb_corner)
  Stage 4: ImageQualityGate (post-warp)
  Stage 5: Hardcoded rounded_rect_mask + Masked CLAHE + Luma Matching
  Stage 6-7: AnomalyDINO (dinov2_vitb14 @ 448, 21 few-shot variants) + Condition Grading
"""

from __future__ import annotations

import base64
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.card_detector import CardDetector  # noqa: E402
from backend.corner_regressor import CornerHeatmapRegressor  # noqa: E402
from backend.detector import PokemonAnomalyDetector  # noqa: E402
from backend.experiment import Experiment, load_config, set_seed  # noqa: E402
from backend.masking import rounded_rect_mask  # noqa: E402
from backend.preprocessing import apply_clahe_masked  # noqa: E402
from backend.quality_gate.image_quality import ImageQualityGate  # noqa: E402
from backend.quality_gate.quick_reject import QuickRejectRaw  # noqa: E402
from backend.rectifier import TARGET_H, TARGET_W, order_quad  # noqa: E402

logger = logging.getLogger(__name__)


def _b64_to_rgb(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _draw_scene_overlay(img_bgr: np.ndarray, raw_q: np.ndarray, refined_q: np.ndarray) -> np.ndarray:
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    thick = max(2, int(round(max(h, w) / 400.0)))
    cv2.polylines(vis, [raw_q.astype(np.int32).reshape(-1, 1, 2)], True, (255, 140, 40), max(1, thick - 1), cv2.LINE_AA)
    cv2.polylines(vis, [refined_q.astype(np.int32).reshape(-1, 1, 2)], True, (40, 235, 80), thick, cv2.LINE_AA)
    for pt in refined_q:
        cv2.circle(vis, (int(round(pt[0])), int(round(pt[1]))), max(4, thick + 2), (40, 235, 80), -1, cv2.LINE_AA)
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def _overlay_rounded_mask_clahe(rect_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    clahe_rgb = apply_clahe_masked(
        rect_rgb,
        (mask >= 0.5).astype(np.uint8) * 255,
        clip_limit=2.0,
        tile_grid_size=(8, 8),
    )
    vis = clahe_rgb.copy()
    excl = mask < 0.5
    vis[excl] = (vis[excl].astype(np.float32) * 0.35 + np.array([235.0, 55.0, 55.0]) * 0.65).astype(np.uint8)
    return vis


def _render_e2e_board(rows: list[dict], out_path: Path) -> None:
    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 4, figsize=(15.5, 4.3 * n_rows), dpi=140)
    if n_rows == 1:
        axes = axes[None, :]
    fig.suptitle(
        "Current Pipeline Inspection (QuickReject -> OBB Heavy -> 4-Corner Heatmap -> QualityGate2 -> RoundedRect+CLAHE -> AnomalyDINO)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    for r, row in enumerate(rows):
        axes[r, 0].imshow(row["scene_rgb"])
        axes[r, 0].set_title(
            f"{row['name']}\nQR1: {row['qr1']} | OBB conf={row['conf']:.2f} (blue=OBB, green=4Corner)",
            fontsize=8.5,
        )
        axes[r, 0].axis("off")

        axes[r, 1].imshow(row["rect_rgb"])
        qg_tag = "PASS" if row["qg_passed"] else "REJECT"
        axes[r, 1].set_title(
            f"Rectified + QG2: {qg_tag} ({row['qg_score']:.2f})\nsharp={row['qg_sharp']:.2f} glare={row['qg_glare']:.2f} exp={row['qg_exp']:.2f}",
            fontsize=8.5,
        )
        axes[r, 1].axis("off")

        axes[r, 2].imshow(row["clahe_mask_rgb"])
        axes[r, 2].set_title("Hardcoded RoundedRect + Masked CLAHE", fontsize=8.5)
        axes[r, 2].axis("off")

        axes[r, 3].imshow(row["heatmap_rgb"])
        axes[r, 3].set_title(
            f"AnomalyDINO ({row['model']}@{row['img_size']})\nScore={row['anom_score']:.4f} -> {row['condition']} (def={row['defect_frac']*100:.1f}%)",
            fontsize=8.5,
            fontweight="bold",
        )
        axes[r, 3].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def _render_stages1to5_board(title: str, rows: list[dict], out_path: Path) -> None:
    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 3, figsize=(12.2, 4.1 * n_rows), dpi=135)
    if n_rows == 1:
        axes = axes[None, :]
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.995)
    for r, row in enumerate(rows):
        axes[r, 0].imshow(row["scene_rgb"])
        axes[r, 0].set_title(
            f"{row['name']}\nQR1: {row['qr1']} | OBB Heavy conf={row['conf']:.2f}",
            fontsize=8.5,
        )
        axes[r, 0].axis("off")

        axes[r, 1].imshow(row["rect_rgb"])
        qg_tag = "PASS" if row["qg_passed"] else "REJECT"
        axes[r, 1].set_title(
            f"4-Corner Heatmap + QG2: {qg_tag} ({row['qg_score']:.2f})\nsharp={row['qg_sharp']:.2f} glare={row['qg_glare']:.2f} exp={row['qg_exp']:.2f}",
            fontsize=8.5,
        )
        axes[r, 1].axis("off")

        axes[r, 2].imshow(row["clahe_mask_rgb"])
        axes[r, 2].set_title("Hardcoded RoundedRect + Masked CLAHE", fontsize=8.5)
        axes[r, 2].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=135)
    plt.close(fig)


def _box_aspect_ratio_main_convention(corners: np.ndarray) -> float:
    sides = [float(np.linalg.norm(corners[(i + 1) % 4] - corners[i])) for i in range(4)]
    sides.sort()
    return sides[0] / sides[3] if sides[3] > 0 else 1.0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    set_seed(int(cfg["project"]["seed"]))

    exp = Experiment("full_pipeline_real_inspection", cfg)
    out_dir = PROJECT_ROOT / "report" / "figures" / "05_segmentation_pipeline" / "current_pipeline_real"
    out_dir.mkdir(parents=True, exist_ok=True)

    qr_cfg = cfg["quality_gate"]["quick_reject"]
    quick_reject = QuickRejectRaw(
        min_width=int(qr_cfg["min_width"]),
        min_height=int(qr_cfg["min_height"]),
        min_pixel_std=float(qr_cfg["min_pixel_std"]),
        min_laplacian_var=float(qr_cfg["min_laplacian_var"]),
    )
    quality_gate = ImageQualityGate()

    obb_det = CardDetector(
        weights_path=str(PROJECT_ROOT / "data/weights/yolo11l_obb_heavy_best.pt"),
        conf=float(cfg["obb"]["inference"]["conf"]),
        iou=float(cfg["obb"]["inference"]["iou"]),
        max_det=int(cfg["obb"]["inference"]["max_det"]),
        use_pbl=False,
    )
    corner_reg = CornerHeatmapRegressor(PROJECT_ROOT / "data/weights/corner_heatmap_best.pt")

    base_mask = rounded_rect_mask(
        TARGET_H,
        TARGET_W,
        corner_radius_frac=float(cfg["masking"]["corner_radius_frac"]),
        erode_frac=float(cfg["masking"]["erode_frac"]),
        feather_px=int(cfg["masking"]["feather_px"]),
    )
    anomaly_det = PokemonAnomalyDetector(
        model_name=str(cfg["anomaly"]["model"]),
        img_size=int(cfg["anomaly"]["img_size"]),
        masking_enabled=True,
        clahe_enabled=True,
        luma_matching=bool(cfg["anomaly"].get("luma_matching", True)),
        subpixel_alignment=bool(cfg["anomaly"].get("subpixel_alignment", False)),
    )

    # 1. End-to-End 7-Stage inspection on all paired real cards
    syn_dir = PROJECT_ROOT / "experiments" / "synthetic-to-real"
    qg_dir = PROJECT_ROOT / "experiments" / "quality-gate-tests"
    pw_dir = PROJECT_ROOT / "experiments" / "prospective-warp"

    paired_items = [
        ("charizard-damaged.jpeg", syn_dir / "charizard-damaged.jpeg", syn_dir / "charizard-reference.webp", "charizard_ref"),
        ("giratina-kanda-damaged.jpg", syn_dir / "giratina-kanda-damaged.jpg", syn_dir / "giratina-kanda-reference.jpeg", "giratina_ref"),
        ("qg/giratina-kanda.jpg", qg_dir / "giratina-kanda.jpg", syn_dir / "giratina-kanda-reference.jpeg", "giratina_ref"),
        ("realgengar-1.jpg", syn_dir / "realgengar-1.jpg", syn_dir / "reference-gengarprime.webp", "gengar_ref"),
        ("realgengar-2.jpg", syn_dir / "realgengar-2.jpg", syn_dir / "reference-gengarprime.webp", "gengar_ref"),
        ("realgengar-3.jpg", syn_dir / "realgengar-3.jpg", syn_dir / "reference-gengarprime.webp", "gengar_ref"),
        ("realgengar-4.jpg", syn_dir / "realgengar-4.jpg", syn_dir / "reference-gengarprime.webp", "gengar_ref"),
        ("realgengar-5.jpg", syn_dir / "realgengar-5.jpg", syn_dir / "reference-gengarprime.webp", "gengar_ref"),
    ]

    e2e_rows = []
    report_records = {"paired_e2e": [], "prospective_warp": [], "quality_gate_tests": []}
    loaded_ref = None

    for label, img_path, ref_path, cid in paired_items:
        if not img_path.exists() or not ref_path.exists():
            continue
        if loaded_ref != cid:
            anomaly_det.load_reference_images([str(ref_path)], card_id=cid)
            loaded_ref = cid

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        qr_ok, qr_reason = quick_reject.evaluate(bgr)
        props = obb_det.propose_quads(bgr)
        if not props:
            continue
        raw_q = order_quad(props[0]["corners"])
        conf = float(props[0]["conf"])
        pred = corner_reg.predict_from_proposal(bgr, raw_q)

        h_i, w_i = bgr.shape[:2]
        ar = _box_aspect_ratio_main_convention(pred.scene_corners)
        area_ratio = float(cv2.contourArea(pred.scene_corners.astype(np.float32)) / max(1, h_i * w_i))
        qg_res = quality_gate.evaluate(
            cv2.cvtColor(pred.rectified_rgb, cv2.COLOR_RGB2BGR),
            detection_confidence=conf,
            box_aspect_ratio=ar,
            box_area_ratio=area_ratio,
            valid_mask=base_mask,
        )

        t0 = time.perf_counter()
        ana = anomaly_det.analyze_patch(pred.rectified_rgb, query_mask=None)
        ana_ms = (time.perf_counter() - t0) * 1000.0

        e2e_rows.append({
            "name": label,
            "qr1": "PASS" if qr_ok else f"FAIL ({qr_reason})",
            "conf": conf,
            "scene_rgb": _draw_scene_overlay(bgr, raw_q, pred.scene_corners),
            "rect_rgb": pred.rectified_rgb,
            "qg_passed": qg_res.passed,
            "qg_score": float(qg_res.score),
            "qg_sharp": float(qg_res.metrics.sharpness),
            "qg_glare": float(qg_res.metrics.glare),
            "qg_exp": float(qg_res.metrics.exposure),
            "clahe_mask_rgb": _overlay_rounded_mask_clahe(pred.rectified_rgb, base_mask),
            "heatmap_rgb": _b64_to_rgb(ana["heatmap_b64"]),
            "anom_score": float(ana["score"]),
            "condition": ana["condition"]["label"],
            "defect_frac": float(ana.get("defect_fraction", 0.0)),
            "model": anomaly_det.model_name,
            "img_size": anomaly_det.img_size,
        })
        report_records["paired_e2e"].append({
            "image": label,
            "qr1_passed": qr_ok,
            "obb_conf": round(conf, 4),
            "qg2_passed": qg_res.passed,
            "qg2_score": round(float(qg_res.score), 4),
            "qg2_sharpness": round(float(qg_res.metrics.sharpness), 4),
            "qg2_glare": round(float(qg_res.metrics.glare), 4),
            "qg2_exposure": round(float(qg_res.metrics.exposure), 4),
            "anomaly_score": round(float(ana["score"]), 4),
            "peak_score": round(float(ana.get("peak_score", 0.0)), 4),
            "defect_fraction": round(float(ana.get("defect_fraction", 0.0)), 4),
            "condition": ana["condition"]["label"],
            "anomaly_ms": round(ana_ms, 1),
        })

    _render_e2e_board(e2e_rows, out_dir / "board_e2e_anomalydino.png")

    # 2. Stages 1-5 on prospective-warp & quality-gate-tests
    def _run_stages1to5(folder: Path, key: str) -> list[dict]:
        rows = []
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            qr_ok, qr_reason = quick_reject.evaluate(bgr)
            props = obb_det.propose_quads(bgr)
            if not props:
                continue
            raw_q = order_quad(props[0]["corners"])
            conf = float(props[0]["conf"])
            pred = corner_reg.predict_from_proposal(bgr, raw_q)
            h_i, w_i = bgr.shape[:2]
            rect_q = cv2.minAreaRect(pred.scene_corners.astype(np.float32))
            rw, rh = rect_q[1]
            ar = max(rw, rh) / max(min(rw, rh), 1e-3)
            area_ratio = float(cv2.contourArea(pred.scene_corners.astype(np.float32)) / max(1, h_i * w_i))
            qg_res = quality_gate.evaluate(
                cv2.cvtColor(pred.rectified_rgb, cv2.COLOR_RGB2BGR),
                detection_confidence=conf,
                box_aspect_ratio=ar,
                box_area_ratio=area_ratio,
                valid_mask=base_mask,
            )
            rows.append({
                "name": p.name,
                "qr1": "PASS" if qr_ok else f"FAIL ({qr_reason})",
                "conf": conf,
                "scene_rgb": _draw_scene_overlay(bgr, raw_q, pred.scene_corners),
                "rect_rgb": pred.rectified_rgb,
                "qg_passed": qg_res.passed,
                "qg_score": float(qg_res.score),
                "qg_sharp": float(qg_res.metrics.sharpness),
                "qg_glare": float(qg_res.metrics.glare),
                "qg_exp": float(qg_res.metrics.exposure),
                "clahe_mask_rgb": _overlay_rounded_mask_clahe(pred.rectified_rgb, base_mask),
            })
            report_records[key].append({
                "image": p.name,
                "qr1_passed": qr_ok,
                "qr1_reason": qr_reason,
                "obb_conf": round(conf, 4),
                "qg2_passed": qg_res.passed,
                "qg2_score": round(float(qg_res.score), 4),
                "qg2_sharpness": round(float(qg_res.metrics.sharpness), 4),
                "qg2_glare": round(float(qg_res.metrics.glare), 4),
                "qg2_exposure": round(float(qg_res.metrics.exposure), 4),
                "qg2_reject_reasons": qg_res.reject_reasons,
            })
        return rows

    pw_rows = _run_stages1to5(pw_dir, "prospective_warp")
    if pw_rows:
        _render_stages1to5_board(
            "Stages 1-5 on prospective-warp/ (QuickReject -> OBB Heavy -> 4-Corner Heatmap -> QG2 -> RoundedRect+CLAHE)",
            pw_rows,
            out_dir / "board_prospective_warp_stages1to5.png",
        )

    qg_rows = _run_stages1to5(qg_dir, "quality_gate_tests")
    if qg_rows:
        # Split into 2 compact boards of 6 rows for crisp visual legibility
        mid = (len(qg_rows) + 1) // 2
        _render_stages1to5_board(
            "Stages 1-5 on quality-gate-tests/ (Part 1)",
            qg_rows[:mid],
            out_dir / "board_quality_gate_part1.png",
        )
        if qg_rows[mid:]:
            _render_stages1to5_board(
                "Stages 1-5 on quality-gate-tests/ (Part 2)",
                qg_rows[mid:],
                out_dir / "board_quality_gate_part2.png",
            )

    (exp.artifacts_dir / "current_pipeline_real_report.json").write_text(json.dumps(report_records, indent=2))
    exp.finish()
    print(json.dumps(report_records, indent=2))


if __name__ == "__main__":
    main()
