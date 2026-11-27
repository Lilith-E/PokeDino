# PokéDINO

PokéDINO is a computer vision system for automated localization, perspective rectification, surface anomaly inspection, and condition grading of collectible Pokémon TCG cards from unconstrained smartphone photographs.

Every card query passes through a seven-stage pipeline configured in [`configs/default.yaml`](configs/default.yaml):

1. **Pre-Detection Quality Screen (`QuickRejectRaw`)**: Fast screening on raw BGR frames checking minimum spatial dimensions (`>= 300 px`), pixel standard deviation (`>= 10.0`), and Laplacian variance (`>= 15.0`).
2. **Oriented Card Localization (`YOLO11l-OBB Heavy`)**: Oriented bounding box detection trained on 18,168 synthetic scenes (`pokemon_obb_unified`), evaluated with adaptive test-time augmentation (`np.rot90` views plus 8% `BORDER_REPLICATE` padding for tight framing) and aspect-ratio gating (`[1.15, 1.65]`, canonical `88/63 ≈ 1.397`).
3. **Perspective Corner Refinement (`obb_corner`)**: `CornerHeatmapRegressor` (MobileNetV3-UNet predicting 4 corner heatmaps at `128x96` with spatial soft-argmax inside a 24% padded canonical proposal), estimating an exact planar homography to warp each card onto `(448, 630)` RGB.
4. **Post-Warp Quality Gate (`ImageQualityGate`)**: Weighted admissibility assessment (`min_score = 0.35`) combining sharpness (`0.35`), exposure (`0.20`), noise (`0.15`), glare (`0.10`), resolution (`0.10`), detection confidence (`0.05`), aspect ratio (`0.03`), and relative frame area (`0.02`, hard reject below 15%).
5. **Perimeter Masking & Radiometric Normalization**: Calibrated analytical `rounded_rect_mask` (`corner_radius_frac = 0.035`, `erode_frac = 0.002`, `feather_px = 1`) paired with Reinhard CIELAB luminance matching and masked CLAHE (`clip_limit = 2.0`, `tile_grid_size = [8, 8]`).
6. **Few-Shot Surface Inspection (`AnomalyDINO`)**: `DINOv2 ViT-B/14-Reg` (`dinov2_vitb14_reg` at `518 px`, `52x37` patch grid, multi-layer blocks `[5, 8, 11]`) matching query patches against a 21-image photometric few-shot memory bank cached on disk (`data/reference_cache/dinov2_features`). Combines masked LAB chromatic normalization, bounded Euclidean ECC sub-pixel alignment, intra-bank patch-variance weighting, spatial-aware $k$-NN (`radius_patches = 3.0`, scaled proportionally to input resolution), connected-component morphology scoring, and dead-zone/gamma JET heatmap rendering.
7. **Condition Grading**: Consolidated three-tier condition assignment (`Near Mint/Mint`, `Good/Excellent`, `Poor/Played`) backed by continuous spatial heatmaps. Threshold recalibration on the `518 px` multi-layer score scale is deferred pending supervised downstream classification.

---

## Architecture Comparison & Retained Baselines

Alternative localization and segmentation backends remain implemented behind [`build_card_detector`](src/backend/card_detector.py) strictly for reproducible comparative evaluation in benchmark scripts:

| Backend | Stage-1 Proposal | Stage-2 Refinement / Masking | Status |
| :--- | :--- | :--- | :--- |
| **`obb_corner`** (Default) | `YOLO11l-OBB Heavy` | 4-Corner Heatmap Regressor + analytical `RoundedRect` | Active pipeline default |
| `obb_unet` | `YOLO11l-OBB Heavy` | Canonical `MobileNetV3-UNet` + corridor line fitting | Comparative baseline |
| `obb_pbl` | `YOLO11s-OBB` | CIE-Lab ring contour sweep (Physical Boundary Lock) | Historical baseline |
| `seg_yolo` / `seg_semantic` | `YOLO11s-Seg` / `MobileNetV3-UNet` | Single-pass segmentation + Huber/edge rectifier | Comparative baseline |

Experimental results across localization (`pokemon_seg`, frozen-ROI corner regression), post-warp masking (`RoundedRect` vs. `CornerMaskHead`, `Canonical UNet`, `SAM2.1`, and `FastSAM-s`), and `DINOv2` backbone ablations are documented in [`report/latex/main.pdf`](report/latex/main.pdf).

---

## Repository Layout

```
PokeDino/
├── configs/
│   └── default.yaml                 # Single configuration source for all 7 stages
├── data/
│   ├── card_catalog.json            # Local catalog of 20,444 cards (pokemontcg.io metadata)
│   ├── weights/                     # Trained checkpoints (gitignored)
│   └── reference_cache/             # Precomputed DINOv2 .npz feature banks (gitignored)
├── report/latex/                    # Thesis report sources and compiled PDF
├── scripts/                         # Dataset generators, training, benchmarks, and unit tests
├── src/
│   ├── backend/
│   │   ├── main.py                  # FastAPI server and REST endpoints
│   │   ├── card_detector.py         # YOLO-OBB inference, adaptive TTA, and unified backend factory
│   │   ├── corner_regressor.py      # 4-Corner Heatmap Regressor (MobileNetV3-UNet + soft-argmax)
│   │   ├── corner_mask_head.py      # Lightweight canonical UNet + mask head baseline
│   │   ├── canonical_refiner.py     # Canonical MobileNetV3-UNet refiner and corridor fitting
│   │   ├── rectifier.py             # Mask-to-quad rectifier with RANSAC/Huber & edge snapping
│   │   ├── detector.py              # AnomalyDINO scoring, ECC alignment, variance norm, heatmaps
│   │   ├── few_shot.py              # 21-variant photometric bank generator and .npz cache
│   │   ├── spatial_morphology.py    # Spatial-aware k-NN and connected-component morphology
│   │   ├── masking.py               # Calibrated rounded-rectangle card mask and grid downsampling
│   │   ├── preprocessing.py         # Masked CLAHE and CIELAB luminance/color matching
│   │   ├── condition.py             # Three-tier condition grading helper
│   │   ├── quality_gate/            # QuickRejectRaw (Stage 1) and ImageQualityGate (Stage 4)
│   │   └── pokemon_api.py           # Catalog lookup and reference scan cache
│   ├── anomalydino_src/             # Vendored AnomalyDINO reference modules (requires numpy < 2.0)
│   └── frontend/
│       └── index.html               # Single-page interactive inspection web UI
└── run_server.py                    # Application launcher (uvicorn on 0.0.0.0:8000)
```

---

## Setup & Local Execution

### Environment

PokéDINO targets Python 3.10+ with PyTorch (CUDA, Apple Silicon MPS, or CPU) and `numpy < 2.0` (pinned at `1.26.4` for vendored `anomalydino_src` compatibility).

```bash
conda activate pokedino
pip install -r requirements.txt
```

Set `POKE_DEVICE=cpu`, `POKE_DEVICE=mps`, or `POKE_DEVICE=cuda` to override automatic accelerator selection.

### Checkpoints

Place trained weights inside `data/weights/` (configured in [`configs/default.yaml`](configs/default.yaml)):
- Active pipeline: `yolo11l_obb_heavy_best.pt`, `corner_heatmap_best.pt`
- Comparative evaluation baselines: `seg_canonical_unet_best.pt`, `yolo11s_obb_finetuned_best.pt`, `yolo11s_seg_best.pt`, `seg_semantic_best.pt`, `sam2.1_t.pt`, `FastSAM-s.pt`

### Web Application

```bash
python run_server.py
```

The interactive UI is served at `http://localhost:8000/app/` and OpenAPI documentation at `http://localhost:8000/docs`. Main endpoints in [`src/backend/main.py`](src/backend/main.py):
- `GET /status`: System state, active detector/anomaly models, and heatmap parameters.
- `GET /search-card` / `POST /load-reference`: Catalog lookup and cached 21-variant DINOv2 reference loading.
- `POST /detect`: Card localization, homography warp, quality gate evaluation, and backend selection (`obb_corner`, `obb_unet`, `obb_pbl`, `seg_yolo`, `seg_semantic`).
- `POST /analyze`: End-to-end 7-stage defect scoring and base64 heatmap generation.
- `POST /re-render-heatmap` / `POST /set-heatmap-params` / `POST /set-threshold`: Live heatmap and threshold controls without re-running the backbone.

---

## Verification & Benchmarks

Run the unit and integration test suites after modifying geometry, masking, anomaly scoring, or API routing:

```bash
python scripts/test_spatial_morphology.py
python scripts/test_condition.py
python scripts/test_rectifier.py
python scripts/test_canonical_refiner.py
python scripts/test_corner_regressor.py
python scripts/test_webapp_backends.py
```

Key comparative and diagnostic scripts:
- `scripts/benchmark_corner_regressor_visual.py`: Frozen-ROI localization comparison across raw OBB, DP-IRLS, `obb_unet`, and `obb_corner`.
- `scripts/benchmark_postwarp_segmentation.py`: Post-warp masking comparison across `rounded_rect_mask`, `CornerMaskHead`, `Canonical UNet`, `SAM2.1`, and `FastSAM-s`.
- `scripts/benchmark_anomaly_reg_res.py` & `scripts/benchmark_anomaly_upgrades.py`: DINOv2 register token, resolution (`448`, `518`, `672`, `896 px`), multi-layer aggregation, LAB color matching, ECC alignment, and patch-variance normalization ablations.
- `scripts/inspect_full_pipeline_real.py`: Full 7-stage visual diagnostic on real held-out smartphone captures.

---

## Author & License

Maintained by Elenoire Scaletta (University of Catania). See repository source headers and project documentation for academic citation and dataset attribution (`pokemon_official_tcg` and `pokemontcg.io`).
