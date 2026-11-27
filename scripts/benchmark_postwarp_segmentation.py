"""Quantitative and qualitative benchmark of post-warp object segmentation masks.

Starts from the unified welded geometric frontend:
  Stage 1: YOLO11l-OBB Heavy (yolo11l_obb_heavy_best.pt)
  Stage 2: 4-Corner Heatmap Regressor (corner_heatmap_best.pt)

Compares masking methods on the exact same rectified (630, 448) card patch:
  1. Hardcoded rounded_rect_mask() baseline
  2. Stage-2 CornerHeatmapUNet mask_head (erode 0 / 1 / 2 px)
  3. Stage-2 Canonical MobileNetV3-UNet mask (erode 0 / 1 px)
  4. Zero-Shot SAM 2.1 multi-prompt post-warp (erode 0 / 1 px)
  5. Zero-Shot FastSAM-s center-prompted post-warp (erode 1 px)

Evaluates:
  - Axis 1: Full-card IoU, 4-Corner Rounded Zone IoU, Perimeter Rim IoU,
            Occlusion/Sleeve IoU, and latency on pokemon_seg/test.
  - Axis 2: Downstream Edge-Wear ROC-AUC, overall ROC-AUC, pristine noise floor,
            and real smartphone separation with Masked CLAHE + AnomalyDINO.
  - Axis 3: Multi-panel qualitative boards (with 4-corner zoom & CLAHE preview)
            across all real captures in experiments/.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.card_detector import CardDetector  # noqa: E402
from backend.corner_regressor import CornerHeatmapRegressor  # noqa: E402
from backend.damage import apply_damage  # noqa: E402
from backend.detector import PokemonAnomalyDetector  # noqa: E402
from backend.experiment import Experiment, load_config, set_seed  # noqa: E402
from backend.masking import finalize_mask, rounded_rect_mask, sam_refine_mask  # noqa: E402
from backend.preprocessing import apply_clahe_masked  # noqa: E402
from backend.rectifier import (  # noqa: E402
    CANON_H,
    CANON_W,
    TARGET_H,
    TARGET_W,
    canonical_obb_box,
    order_quad,
)
from backend.seg_detector import MobileNetV3UNet, bgr_to_imagenet_tensor  # noqa: E402
from scripts.benchmark_quality_gate_perspective import _gather_real_images  # noqa: E402

logger = logging.getLogger(__name__)


def _corner_zone_mask(h: int = TARGET_H, w: int = TARGET_W, box_px: int = 44) -> np.ndarray:
    """Boolean mask selecting the four square corner regions where rounded corners occur."""
    m = np.zeros((h, w), dtype=bool)
    m[:box_px, :box_px] = True
    m[:box_px, w - box_px :] = True
    m[h - box_px :, :box_px] = True
    m[h - box_px :, w - box_px :] = True
    return m


def _rim_zone_mask(h: int = TARGET_H, w: int = TARGET_W, rim_px: int = 14) -> np.ndarray:
    """Boolean mask selecting the outer perimeter band of thickness ``rim_px``."""
    m = np.ones((h, w), dtype=bool)
    m[rim_px : h - rim_px, rim_px : w - rim_px] = False
    return m


def _iou_bool(pred: np.ndarray, gt: np.ndarray, region: Optional[np.ndarray] = None) -> float:
    p = pred > 0.5
    g = gt > 0.5
    if region is not None:
        p = np.logical_and(p, region)
        g = np.logical_and(g, region)
    union = float(np.logical_or(p, g).sum())
    if union <= 0.0:
        return 1.0
    return float(np.logical_and(p, g).sum()) / union


def _run_canonical_unet_on_rectified(
    rect_rgb: np.ndarray,
    unet_model: MobileNetV3UNet,
    device: str,
) -> np.ndarray:
    """Embed rectified (630, 448) card at 1:1 scale inside (768, 544) canvas and run Canonical UNet."""
    rect_bgr = cv2.cvtColor(rect_rgb, cv2.COLOR_RGB2BGR)
    nom = canonical_obb_box((CANON_H, CANON_W), (TARGET_H, TARGET_W))
    x0, y0 = int(round(float(nom[0, 0]))), int(round(float(nom[0, 1])))
    x1, y1 = x0 + TARGET_W, y0 + TARGET_H
    canvas = np.zeros((CANON_H, CANON_W, 3), dtype=np.uint8)
    canvas[y0:y1, x0:x1] = rect_bgr
    tensor = bgr_to_imagenet_tensor(canvas, (CANON_H, CANON_W), device)
    with torch.inference_mode():
        logits = unet_model(tensor)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy().astype(np.float32)
    return prob[y0:y1, x0:x1]


def _run_fastsam_postwarp(rect_rgb: np.ndarray, fastsam_model) -> np.ndarray:
    """Run FastSAM-s on the rectified RGB card patch with center foreground prompt."""
    h, w = rect_rgb.shape[:2]
    rect_bgr = cv2.cvtColor(rect_rgb, cv2.COLOR_RGB2BGR)
    try:
        results = fastsam_model(rect_bgr, retina_masks=True, imgsz=640, conf=0.25, iou=0.7, verbose=False)
        if results and results[0].masks is not None and len(results[0].masks.data) > 0:
            masks = results[0].masks.data.float().cpu().numpy()
            # Select mask covering the card center with highest non-trivial coverage in [0.40, 0.99]
            cy, cx = masks.shape[1] // 2, masks.shape[2] // 2
            best_m, best_score = None, -1.0
            for m in masks:
                area_frac = float(m.mean())
                if area_frac < 0.35 or area_frac > 0.995:
                    continue
                center_hit = 1.0 if m[cy, cx] > 0.5 else 0.0
                sc = center_hit + area_frac
                if sc > best_score:
                    best_score = sc
                    best_m = m
            if best_m is not None:
                return cv2.resize(best_m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    except Exception as exc:
        logger.warning("FastSAM post-warp failed: %s", exc)
    return np.ones((h, w), dtype=np.float32)


def _overlay_mask(img_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vis = img_rgb.copy()
    excl = mask < 0.5
    vis[excl] = (vis[excl].astype(np.float32) * 0.30 + np.array([235.0, 50.0, 50.0]) * 0.70).astype(np.uint8)
    edge = cv2.Canny((mask >= 0.5).astype(np.uint8) * 255, 50, 150)
    vis[edge > 0] = [30, 255, 130]
    return vis


def _corner_zoom_grid(vis_rgb: np.ndarray, box_px: int = 56) -> np.ndarray:
    h, w = vis_rgb.shape[:2]
    tl = cv2.resize(vis_rgb[:box_px, :box_px], (112, 112), interpolation=cv2.INTER_NEAREST)
    tr = cv2.resize(vis_rgb[:box_px, w - box_px :], (112, 112), interpolation=cv2.INTER_NEAREST)
    bl = cv2.resize(vis_rgb[h - box_px :, :box_px], (112, 112), interpolation=cv2.INTER_NEAREST)
    br = cv2.resize(vis_rgb[h - box_px :, w - box_px :], (112, 112), interpolation=cv2.INTER_NEAREST)
    return np.vstack([np.hstack([tl, tr]), np.hstack([bl, br])])


def _render_real_mask_board(
    title: str,
    rect_rgb: np.ndarray,
    masks: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    cols = ["Rectified 448x630"] + list(masks.keys())
    n_cols = len(cols)
    fig, axes = plt.subplots(3, n_cols, figsize=(3.1 * n_cols, 10.6), dpi=140)
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.992)

    axes[0, 0].imshow(rect_rgb)
    axes[0, 0].set_title("Rectified Card\n(OBB Heavy + 4-Corner)", fontsize=8.5, fontweight="bold")
    axes[0, 0].axis("off")
    axes[1, 0].imshow(_corner_zoom_grid(rect_rgb))
    axes[1, 0].set_title("4-Corner Zoom", fontsize=8)
    axes[1, 0].axis("off")
    axes[2, 0].imshow(rect_rgb)
    axes[2, 0].set_title("Original Lighting", fontsize=8)
    axes[2, 0].axis("off")

    for c_idx, (name, mask) in enumerate(masks.items(), start=1):
        ov = _overlay_mask(rect_rgb, mask)
        clahe_img = apply_clahe_masked(rect_rgb, (mask >= 0.5).astype(np.uint8) * 255, clip_limit=2.0, tile_grid_size=(8, 8))
        axes[0, c_idx].imshow(ov)
        axes[0, c_idx].set_title(name, fontsize=8.5, fontweight="bold")
        axes[0, c_idx].axis("off")

        axes[1, c_idx].imshow(_corner_zoom_grid(ov))
        axes[1, c_idx].set_title("Rounded Corners (TL/TR/BL/BR)", fontsize=7.5)
        axes[1, c_idx].axis("off")

        axes[2, c_idx].imshow(clahe_img)
        axes[2, c_idx].set_title("Masked CLAHE Output", fontsize=7.5)
        axes[2, c_idx].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def _eval_downstream_edge_wear(
    mask_builders: dict[str, Callable[[np.ndarray, Optional[np.ndarray]], np.ndarray]],
    cfg: dict,
    exp: Experiment,
    corner_reg: CornerHeatmapRegressor,
    obb_det: CardDetector,
) -> dict:
    """Measure Edge-Wear ROC-AUC, overall ROC-AUC, and real-capture separation per masking strategy."""
    real_dir = PROJECT_ROOT / "experiments" / "synthetic-to-real"
    ref_candidates = [
        ("charizard", real_dir / "charizard-reference.webp"),
        ("gengar", real_dir / "reference-gengarprime.webp"),
        ("giratina", real_dir / "giratina-kanda-reference.jpeg"),
    ]
    ref_cards = [(cid, p) for cid, p in ref_candidates if p.exists()]
    if not ref_cards:
        return {}

    # Build deterministic synthetic dataset on clean scans (pristine + edge_wear + scratch + crease)
    synth_samples: list[tuple[str, Path, np.ndarray, np.ndarray, str, int]] = []
    # Pre-cache rectified real captures too
    real_pairs = [
        ("charizard-damaged", real_dir / "charizard-damaged.jpeg", "charizard"),
        ("giratina-kanda-damaged", real_dir / "giratina-kanda-damaged.jpg", "giratina"),
        ("realgengar-1", real_dir / "realgengar-1.jpg", "gengar"),
        ("realgengar-2", real_dir / "realgengar-2.jpg", "gengar"),
        ("realgengar-3", real_dir / "realgengar-3.jpg", "gengar"),
    ]
    real_rectified = {}
    for rname, rpath, cid in real_pairs:
        if not rpath.exists():
            continue
        bgr = cv2.imread(str(rpath), cv2.IMREAD_COLOR)
        props = obb_det.propose_quads(bgr)
        if not props:
            continue
        pred = corner_reg.predict_from_proposal(bgr, order_quad(props[0]["corners"]))
        real_rectified[rname] = (cid, pred.rectified_rgb, pred.warped_mask)

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        rng = np.random.default_rng(42)
        for cid, rpath in ref_cards:
            ref_bgr = cv2.imread(str(rpath), cv2.IMREAD_COLOR)
            ref_bgr = cv2.resize(ref_bgr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LANCZOS4)
            ref_bgra = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2BGRA)

            def _corner_mask_for(bgr_card: np.ndarray) -> np.ndarray:
                pad = 80
                canvas = cv2.copyMakeBorder(bgr_card, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(210, 210, 210))
                q_init = np.array([[pad, pad], [pad + TARGET_W, pad], [pad + TARGET_W, pad + TARGET_H], [pad, pad + TARGET_H]], dtype=np.float64)
                return corner_reg.predict_from_proposal(canvas, q_init).warped_mask

            # 3 pristine photometric variants per card
            for pi in range(3):
                alpha = float(rng.uniform(0.93, 1.07))
                beta = float(rng.uniform(-8, 8))
                p_bgr = np.clip(ref_bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                out_p = tmp_dir / f"{cid}_pristine_{pi}.png"
                cv2.imwrite(str(out_p), p_bgr)
                synth_samples.append((cid, out_p, cv2.cvtColor(p_bgr, cv2.COLOR_BGR2RGB), _corner_mask_for(p_bgr), "pristine", 0))
            # Edge-wear (3 severities x 2 seeds) + scratch + crease
            for sev in (0.22, 0.45, 0.80):
                for si in range(2):
                    ew_bgr = apply_damage(ref_bgra, defect="edge_wear", severity=sev, rng=random.Random(100 + si + int(sev * 100)))[:, :, :3]
                    out_ew = tmp_dir / f"{cid}_ew_{sev:.2f}_{si}.png"
                    cv2.imwrite(str(out_ew), ew_bgr)
                    synth_samples.append((cid, out_ew, cv2.cvtColor(ew_bgr, cv2.COLOR_BGR2RGB), _corner_mask_for(ew_bgr), "edge_wear", 1))
                for dtype in ("scratches", "crease"):
                    d_bgr = apply_damage(ref_bgra, defect=dtype, severity=sev, rng=random.Random(200 + int(sev * 100)))[:, :, :3]
                    out_d = tmp_dir / f"{cid}_{dtype}_{sev:.2f}.png"
                    cv2.imwrite(str(out_d), d_bgr)
                    synth_samples.append((cid, out_d, cv2.cvtColor(d_bgr, cv2.COLOR_BGR2RGB), _corner_mask_for(d_bgr), dtype, 1))

        # Precompute masks for each method on every synthetic & real patch
        ad = PokemonAnomalyDetector(
            model_name="dinov2_vitb14",
            img_size=448,
            masking_enabled=True,
            clahe_enabled=True,
            luma_matching=True,
            subpixel_alignment=False,
        )

        # Save real rectified patches once to pass into analyze_patch
        results_by_method = {}
        for m_name, builder in mask_builders.items():
            y_all, s_all = [], []
            y_ew, s_ew = [], []
            pristine_scores = []

            # Prebuild masks per card
            for cid, rpath in ref_cards:
                ad.load_reference_images([str(rpath)], card_id=f"segbench_{cid}")
                for s_cid, s_path, s_rgb, s_cmask, s_type, y in synth_samples:
                    if s_cid != cid:
                        continue
                    q_mask = builder(s_rgb, s_cmask)
                    res = ad.analyze_patch(s_rgb, query_mask=q_mask)
                    sc = float(res["score"])
                    y_all.append(y)
                    s_all.append(sc)
                    if y == 0:
                        pristine_scores.append(sc)
                        y_ew.append(0)
                        s_ew.append(sc)
                    elif s_type == "edge_wear":
                        y_ew.append(1)
                        s_ew.append(sc)

            real_scores = {}
            for rname, (rcid, r_rgb, r_cmask) in real_rectified.items():
                rpath = dict(ref_cards)[rcid]
                ad.load_reference_images([str(rpath)], card_id=f"segbench_{rcid}")
                q_mask = builder(r_rgb, r_cmask)
                res = ad.analyze_patch(r_rgb, query_mask=q_mask)
                real_scores[rname] = {
                    "score": round(float(res["score"]), 4),
                    "condition": res["condition"]["label"],
                }

            ew_arr = np.asarray(s_ew)
            y_ew_arr = np.asarray(y_ew)
            ew_pos = ew_arr[y_ew_arr == 1]
            ew_neg = ew_arr[y_ew_arr == 0]
            pooled = float(np.sqrt(0.5 * (ew_pos.var() + ew_neg.var()) + 1e-12))
            cohen_ew = float((ew_pos.mean() - ew_neg.mean()) / pooled) if pooled > 0 else 0.0

            results_by_method[m_name] = {
                "roc_auc_all": round(float(roc_auc_score(y_all, s_all)), 4),
                "roc_auc_edge_wear": round(float(roc_auc_score(y_ew, s_ew)), 4),
                "cohens_d_edge_wear": round(cohen_ew, 4),
                "pristine_mean": round(float(np.mean(pristine_scores)), 4),
                "pristine_std": round(float(np.std(pristine_scores)), 4),
                "real_captures": real_scores,
            }
            exp.logger.info(
                "Anomaly [%s] ROC-All=%.4f | EdgeWear-AUC=%.4f (d=%.3f) | Pristine=%.4f+-%.4f",
                m_name,
                results_by_method[m_name]["roc_auc_all"],
                results_by_method[m_name]["roc_auc_edge_wear"],
                cohen_ew,
                results_by_method[m_name]["pristine_mean"],
                results_by_method[m_name]["pristine_std"],
            )
    return results_by_method


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark post-warp object segmentation masks on OBB Heavy + 4-Corner Heatmap")
    parser.add_argument("--max-synth-scenes", type=int, default=120)
    parser.add_argument("--skip-anomaly", action="store_true")
    parser.add_argument("--skip-real-boards", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    set_seed(int(cfg["project"]["seed"]))

    exp = Experiment("postwarp_object_segmentation_benchmark", cfg)
    out_fig_dir = PROJECT_ROOT / "report" / "figures" / "05_segmentation_pipeline" / "postwarp_masking"
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    # Welded geometric frontend: YOLO11l-OBB Heavy + 4-Corner Heatmap
    obb_det = CardDetector(
        weights_path=str(PROJECT_ROOT / "data/weights/yolo11l_obb_heavy_best.pt"),
        conf=float(cfg["obb"]["inference"]["conf"]),
        iou=float(cfg["obb"]["inference"]["iou"]),
        max_det=int(cfg["obb"]["inference"]["max_det"]),
        use_pbl=False,
    )
    corner_reg = CornerHeatmapRegressor(PROJECT_ROOT / "data/weights/corner_heatmap_best.pt")

    # Stage-2 Canonical UNet weights
    canon_unet = MobileNetV3UNet(pretrained=False)
    ckpt = torch.load(str(PROJECT_ROOT / "data/weights/seg_canonical_unet_best.pt"), map_location=corner_reg.device, weights_only=True)
    canon_unet.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    canon_unet.to(corner_reg.device).eval()

    # Zero-Shot SAM 2.1 & FastSAM-s
    from ultralytics import FastSAM, SAM

    sam2_model = SAM(str(PROJECT_ROOT / "data/weights/sam2.1_t.pt"))
    fastsam_model = FastSAM(str(PROJECT_ROOT / "data/weights/FastSAM-s.pt"))

    # Mask builder wrappers on rectified (630, 448) patch
    hardcoded_base = rounded_rect_mask(
        TARGET_H,
        TARGET_W,
        corner_radius_frac=float(cfg["masking"]["corner_radius_frac"]),
        erode_frac=float(cfg["masking"]["erode_frac"]),
        feather_px=int(cfg["masking"]["feather_px"]),
    )

    def _build_hardcoded(rect_rgb: np.ndarray, cmask: Optional[np.ndarray]) -> np.ndarray:
        return hardcoded_base

    def _build_corner_head(erode_px: int, feather_px: int):
        def _fn(rect_rgb: np.ndarray, cmask: Optional[np.ndarray]) -> np.ndarray:
            if cmask is None:
                return hardcoded_base
            return finalize_mask(cmask, threshold=0.5, erode_px=erode_px, feather_px=feather_px)
        return _fn

    def _build_canon_unet(erode_px: int, feather_px: int):
        def _fn(rect_rgb: np.ndarray, cmask: Optional[np.ndarray]) -> np.ndarray:
            p = _run_canonical_unet_on_rectified(rect_rgb, canon_unet, corner_reg.device)
            return finalize_mask(p, threshold=0.5, erode_px=erode_px, feather_px=feather_px)
        return _fn

    def _build_sam2(erode_px: int, feather_px: int):
        def _fn(rect_rgb: np.ndarray, cmask: Optional[np.ndarray]) -> np.ndarray:
            p = sam_refine_mask(rect_rgb, use_corner_negatives=True, model_instance=sam2_model)
            if p is None:
                return hardcoded_base
            return finalize_mask(p, threshold=0.5, erode_px=erode_px, feather_px=feather_px)
        return _fn

    def _build_fastsam(erode_px: int, feather_px: int):
        def _fn(rect_rgb: np.ndarray, cmask: Optional[np.ndarray]) -> np.ndarray:
            p = _run_fastsam_postwarp(rect_rgb, fastsam_model)
            return finalize_mask(p, threshold=0.5, erode_px=erode_px, feather_px=feather_px)
        return _fn

    mask_builders = {
        "1. Hardcoded RoundedRect": _build_hardcoded,
        "2a. CornerMaskHead (erode=0)": _build_corner_head(0, 1),
        "2b. CornerMaskHead (erode=1)": _build_corner_head(1, 1),
        "2c. CornerMaskHead (erode=2)": _build_corner_head(2, 1),
        "3a. Canonical UNet (erode=0)": _build_canon_unet(0, 1),
        "3b. Canonical UNet (erode=1)": _build_canon_unet(1, 1),
        "4a. SAM2.1 MultiPrompt (erode=0)": _build_sam2(0, 1),
        "4b. SAM2.1 MultiPrompt (erode=1)": _build_sam2(1, 1),
        "5. FastSAM-s PostWarp (erode=1)": _build_fastsam(1, 1),
    }

    # --- AXIS 1: Geometric Rounded-Corner & Occlusion Fidelity (pokemon_seg/test) ---
    ds_root = PROJECT_ROOT / "data" / "datasets" / "pokemon_seg"
    img_dir = ds_root / "images" / "test"
    meta_dir = ds_root / "meta" / "test"
    mask_dir = ds_root / "masks" / "test"

    single_imgs = []
    for p in sorted(img_dir.glob("*.jpg")):
        mp = meta_dir / f"{p.stem}.json"
        if mp.exists():
            meta = json.loads(mp.read_text())
            if len(meta.get("cards", [])) == 1:
                single_imgs.append((p, meta))
    chosen = single_imgs[: args.max_synth_scenes]

    corner_zone = _corner_zone_mask(TARGET_H, TARGET_W, box_px=44)
    rim_zone = _rim_zone_mask(TARGET_H, TARGET_W, rim_px=14)
    dst_rect = np.array([[0, 0], [TARGET_W - 1, 0], [TARGET_W - 1, TARGET_H - 1], [0, TARGET_H - 1]], dtype=np.float32)

    geo_stats = {
        m: {"full_iou": [], "corner_iou": [], "rim_iou": [], "occ_iou": [], "sleeve_iou": [], "lat_ms": []}
        for m in mask_builders
    }

    for idx, (img_path, meta) in enumerate(chosen):
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        gt_mask_scene = cv2.imread(str(mask_dir / f"{img_path.stem}.png"), cv2.IMREAD_GRAYSCALE)
        if bgr is None or gt_mask_scene is None:
            continue
        props = obb_det.propose_quads(bgr)
        if not props:
            continue
        raw_q = order_quad(props[0]["corners"])
        pred = corner_reg.predict_from_proposal(bgr, raw_q)

        # Warp scene GT mask into exact rectified (630, 448) frame of pred.scene_corners
        M_gt = cv2.getPerspectiveTransform(pred.scene_corners.astype(np.float32), dst_rect)
        gt_rect = cv2.warpPerspective(
            (gt_mask_scene > 127).astype(np.float32),
            M_gt,
            (TARGET_W, TARGET_H),
            flags=cv2.INTER_NEAREST,
        )
        tags = set(meta["cards"][0].get("tags", []))

        for m_name, builder in mask_builders.items():
            t0 = time.perf_counter()
            pred_m = builder(pred.rectified_rgb, pred.warped_mask)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            geo_stats[m_name]["lat_ms"].append(dt_ms)
            geo_stats[m_name]["full_iou"].append(_iou_bool(pred_m, gt_rect))
            geo_stats[m_name]["corner_iou"].append(_iou_bool(pred_m, gt_rect, corner_zone))
            geo_stats[m_name]["rim_iou"].append(_iou_bool(pred_m, gt_rect, rim_zone))
            if "occlusion" in tags:
                geo_stats[m_name]["occ_iou"].append(_iou_bool(pred_m, gt_rect))
            if "sleeve" in tags:
                geo_stats[m_name]["sleeve_iou"].append(_iou_bool(pred_m, gt_rect))

        if (idx + 1) % 30 == 0:
            logger.info("Axis 1 progress: %d / %d scenes", idx + 1, len(chosen))

    geo_summary = {}
    for m_name, st in geo_stats.items():
        geo_summary[m_name] = {
            "n": len(st["full_iou"]),
            "full_iou_mean": round(float(np.mean(st["full_iou"])), 4) if st["full_iou"] else 0.0,
            "corner_zone_iou_mean": round(float(np.mean(st["corner_iou"])), 4) if st["corner_iou"] else 0.0,
            "rim_iou_mean": round(float(np.mean(st["rim_iou"])), 4) if st["rim_iou"] else 0.0,
            "occlusion_iou_mean": round(float(np.mean(st["occ_iou"])), 4) if st["occ_iou"] else 0.0,
            "sleeve_iou_mean": round(float(np.mean(st["sleeve_iou"])), 4) if st["sleeve_iou"] else 0.0,
            "mask_latency_ms": round(float(np.mean(st["lat_ms"])), 2) if st["lat_ms"] else 0.0,
        }

    # --- AXIS 2: Downstream Edge-Wear AUC + Real Card Separation ---
    anomaly_summary = {}
    if not args.skip_anomaly:
        anomaly_summary = _eval_downstream_edge_wear(mask_builders, cfg, exp, corner_reg, obb_det)

    # --- AXIS 3: Visual Boards across Many Real Images ---
    if not args.skip_real_boards:
        real_items = _gather_real_images()
        board_builders = {
            "Hardcoded\nRoundedRect": mask_builders["1. Hardcoded RoundedRect"],
            "CornerMaskHead\n(erode=1)": mask_builders["2b. CornerMaskHead (erode=1)"],
            "Canonical UNet\n(erode=1)": mask_builders["3b. Canonical UNet (erode=1)"],
            "SAM2.1 MultiPrompt\n(erode=0)": mask_builders["4a. SAM2.1 MultiPrompt (erode=0)"],
            "FastSAM-s\n(erode=1)": mask_builders["5. FastSAM-s PostWarp (erode=1)"],
        }
        for tag, img_path in real_items:
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            props = obb_det.propose_quads(bgr)
            if not props:
                continue
            pred = corner_reg.predict_from_proposal(bgr, order_quad(props[0]["corners"]))
            masks_out = {k: fn(pred.rectified_rgb, pred.warped_mask) for k, fn in board_builders.items()}
            _render_real_mask_board(
                f"Post-Warp Object Segmentation (OBB Heavy + 4-Corner Heatmap) — {tag}/{img_path.name}",
                pred.rectified_rgb,
                masks_out,
                out_fig_dir / f"mask_board_{img_path.stem}.png",
            )

    # Summary charts
    names = list(geo_summary.keys())
    short_names = [n.split(". ", 1)[1] if ". " in n else n for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12.5, 5.2), dpi=140)
    w = 0.25
    ax.bar(x - w, [geo_summary[n]["full_iou_mean"] for n in names], w, label="Full Card IoU", color="#2563eb")
    ax.bar(x, [geo_summary[n]["corner_zone_iou_mean"] for n in names], w, label="4-Corner Rounded Zone IoU", color="#10b981")
    ax.bar(x + w, [geo_summary[n]["occlusion_iou_mean"] for n in names], w, label="Occlusion Subset IoU", color="#f59e0b")
    ax.set_xticks(x, short_names, rotation=24, ha="right", fontsize=8.5)
    ax.set_ylim(0.75, 1.01)
    ax.set_ylabel("Pixel Mask IoU")
    ax.set_title("Post-Warp Segmentation Quality on OBB Heavy + 4-Corner Heatmap")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    p_geo = exp.save_plot(fig, "mask_geometry_comparison")
    (out_fig_dir / "mask_geometry_comparison.png").write_bytes(p_geo.read_bytes())

    if anomaly_summary:
        fig2, ax2 = plt.subplots(figsize=(12.5, 5.0), dpi=140)
        w2 = 0.35
        ax2.bar(x - w2 / 2, [anomaly_summary[n]["roc_auc_all"] for n in names], w2, label="ROC-AUC (All Defects)", color="#6366f1")
        ax2.bar(x + w2 / 2, [anomaly_summary[n]["roc_auc_edge_wear"] for n in names], w2, label="ROC-AUC (Edge-Wear)", color="#ec4899")
        ax2.set_xticks(x, short_names, rotation=24, ha="right", fontsize=8.5)
        ax2.set_ylim(0.40, 1.02)
        ax2.set_ylabel("ROC-AUC")
        ax2.set_title("Downstream AnomalyDINO + Masked CLAHE Separability by Masking Strategy")
        ax2.grid(axis="y", alpha=0.25)
        ax2.legend()
        fig2.tight_layout()
        p_anom = exp.save_plot(fig2, "edge_wear_auc_comparison")
        (out_fig_dir / "edge_wear_auc_comparison.png").write_bytes(p_anom.read_bytes())

    report = {"geometry": geo_summary, "anomaly": anomaly_summary}
    (exp.artifacts_dir / "postwarp_segmentation_summary.json").write_text(json.dumps(report, indent=2))
    exp.finish()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
