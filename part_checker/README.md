# CAD-to-Real Assembly Part Presence & Location Checker

A modular computer vision pipeline for **Problem Statement 1** (verifying whether CAD assembly parts are `PRESENT`, `ABSENT`, or `OCCLUDED` in physical photographs) and **Problem Statement 2** (verifying component locations, searching for relocated/misplaced parts across the assembly via 1-to-1 Hungarian matching, and measuring pixel displacement).

---

## Project Structure

```text
part_checker/
├── config.yaml                 # Configurable data path, ps1/ps2 output paths, alignment & thresholds
├── ps1_main.py                 # Standalone Problem Statement 1 CLI (presence/absence -> outputs/ps1/)
├── ps2_main.py                 # Standalone Problem Statement 2 CLI (location/anomaly -> outputs/ps2/)
├── main.py                     # Unified CLI wrapper running PS1, PS2, or both
├── requirements.txt
├── README.md
├── docs/
│   └── architecture.md         # Problem Statement 2 system design (location & dimensions)
├── notebooks/
│   └── demo.ipynb              # Interactive walkthrough with visualizations
├── outputs/
│   ├── data_report.md          # Dataset exploration & mask anti-aliasing findings
│   ├── ps1/                    # Strictly Problem Statement 1 outputs
│   │   ├── summary.csv
│   │   ├── score_distribution.png
│   │   └── <sample_id>/
│   │       ├── results.json
│   │       ├── overlay_real.png
│   │       ├── overlay_cad.png
│   │       └── comparison_panel.png
│   └── ps2/                    # Strictly Problem Statement 2 outputs
│       ├── location_summary.csv
│       └── <sample_id>/
│           ├── location_results.json
│           └── location_verification.png
├── tests/
│   └── test_location_check.py  # Automated pytest validation suite (14 tests)
└── src/
    ├── io_utils.py             # Shared: Sample discovery, image/mask/JSON loading, AA mask cleanup
    ├── alignment.py            # Shared: Swappable CAD-to-Real alignment (SIFT/ORB + Gradient ECC)
    ├── presence_classical.py   # PS1 Method A: Edge recall, gradient NCC, SSIM, Lab contrast & texture
    ├── presence_deep.py        # PS1 Method B: DINOv2 / CLIP masked patch-token cosine similarity
    ├── ensemble.py             # PS1 weighted ensemble & margin-based confidence calibration
    ├── visualize_ps1.py        # PS1 visualizations: overlays, 4-panel comparison, score distribution
    ├── pipeline_ps1.py         # PS1 execution pipeline & runtime helpers
    ├── location_check.py       # PS2: Expected ROI, candidate search, 1-to-1 Hungarian, rot/bnd/anomaly
    ├── visualize_ps2.py        # PS2 visualizations: expected vs. real location & displacement arrows
    ├── pipeline_ps2.py         # PS2 execution pipeline
    └── visualize.py            # Backward-compatible re-exports from visualize_ps1 & visualize_ps2
```

---

## Setup & Usage

### 1. Install Dependencies
```bash
cd part_checker
pip install -r requirements.txt
```
*(Runs on CPU out of the box; uses CUDA GPU automatically if available. The first deep/ensemble run downloads `facebook/dinov2-small` (~88 MB) from Hugging Face Hub and caches it locally.)*

### 2. Run the Pipeline
```bash
# Problem Statement 1 standalone (writes strictly to outputs/ps1/)
python ps1_main.py --method ensemble --synthetic-test

# Problem Statement 2 standalone (writes strictly to outputs/ps2/)
python ps2_main.py --method ensemble --synthetic-test

# Combined wrapper (writes to outputs/ps1/ and outputs/ps2/ cleanly)
python main.py --data ../AI_sample_CAD-20261204T163326Z-1-001/AI_sample_CAD --out outputs --method ensemble --problem-statement all --check-location --synthetic-test

# PS2 location verification with classical-only mode (fast CPU)
python ps2_main.py --method classical

# Run automated synthetic & controlled relocation pytest suite
python -m pytest -v tests/test_location_check.py
```

---

## Approach & Key Engineering Findings

### 1. Data Discovery & Mask Anti-Aliasing Cleanup ([`outputs/data_report.md`](outputs/data_report.md))
- The dataset contains two base assemblies (`AI_sample_CAD` at `3024x4032` and `TestCase2` at `2176x2902`) and 5 evaluation images (`Sample1_BG_00`, `Sample1_TestImage`, `Sample1_TestImage2`, `Sample1_TestImage3`, and `TestCase2`), each listing **32 parts** in `0000.json`.
- `Mask_00_00.bmp` stores `StencilValue` in the Red channel (`BGR = (0, 0, StencilValue)`).
- **Critical discovery**: Anti-aliasing along rendered CAD mask edges interpolates integer stencil IDs, creating 1-pixel-wide boundary slivers that falsely trigger occluded back-side part IDs (e.g., `side_cover` raw area `4,333` px in Sample 1 and `Bolts_M10_4` raw area `1,746` px in TestCase2 both vanish to `0` px under a `3x3` morphological opening).
- Applying `3x3` morphological opening + `min_visible_pixels: 100` cleanly separates the genuinely visible CAD parts (**14** in Sample 1, **8** in TestCase2) from occluded/back-side parts (**18** in Sample 1, **24** in TestCase2), which are labeled `OCCLUDED` rather than scoring boundary noise.

### 2. Safe CAD-to-Real Alignment ([`src/alignment.py`](src/alignment.py))
- Overlay inspection confirmed that the CAD renders (`FG_00.png`) and Real photos (`BG_00*.png`) are already captured from nearly identical camera poses (~5–15 px local offset; foreground-vs-mask IoU `0.9781` and `0.9985`).
- Naive ORB/SIFT feature matching between dark-blue CAD renders and cluttered real backgrounds produces false homographies (`5–6` RANSAC inliers). Therefore `alignment.py` tries SIFT/ORB + RANSAC and gradient-magnitude ECC, validates scale/corner-shift sanity bounds, and **only applies a warp if CAD-to-Real edge recall strictly improves** (`min_edge_gain`).

### 3. Presence Scoring: Method A vs. Method B vs. Ensemble
- **Method A — Classical CV ([`src/presence_classical.py`](src/presence_classical.py))**: Combines CLAHE Canny edge recall (`w=0.45`), shift-tolerant (`±8` px) Sobel gradient-magnitude correlation (`w=0.20`), z-scored masked SSIM (`w=0.10`), and local Lab foreground-vs-surround contrast + interior texture energy (`w=0.25`).
- **Method B — Deep Features ([`src/presence_deep.py`](src/presence_deep.py))**: Crops a padded square context ROI around each part, extracts `facebook/dinov2-small` spatial patch tokens, pools inside the downsampled part mask, and combines pooled + spatial patch-wise cosine similarity with surround-distinctiveness damping.
- **Ensemble ([`src/ensemble.py`](src/ensemble.py))**: Weighted combination (`0.60 * Classical + 0.40 * DINOv2`, threshold `0.49`).
  - *Why the ensemble works*: DINOv2 excels at catching semantic corruption/inpainting (`Sample1_TestImage3` scribbled bolt drops from `0.5338` to `0.3542`), whereas Classical edge/gradient features cleanly distinguish a **3D protruding hex bolt** (`edge_recall = 0.84–0.92`) from an **empty circular bolt hole** (`edge_recall = 0.34–0.45` in `TestCase2`), where synthetic yellow-vs-grey CAD material differences compress DINOv2 similarity.

---

## Results Summary

> **Ground-Truth Note**: No ground-truth presence/absence label file is provided in the dataset, so we do **not** claim supervised accuracy percentages. Instead, we report per-sample counts, score distributions ([`outputs/ps1/score_distribution.png`](outputs/ps1/score_distribution.png)), threshold justification, and a synthetic erasure sanity check.

### Per-Sample Summary (Ensemble, Threshold = `0.49`)

| Sample ID | Total | Visible | PRESENT | ABSENT | OCCLUDED | Flagged ABSENT Parts & Scores |
|---|---:|---:|---:|---:|---:|---|
| `Sample1_BG_00` | 32 | 14 | 13 | 1 | 18 | `hex nut ... .003` (`sv=27`, `0.2455`, missing at top-left outer edge) |
| `Sample1_TestImage` | 32 | 14 | 11 | 3 | 18 | `large_washer_1` (`0.0998`), `hex nut ... .021` (`0.1041`), `hex nut ... .003` (`0.2455`) |
| `Sample1_TestImage2` | 32 | 14 | 13 | 1 | 18 | `hex nut ... .003` (`0.2455`) |
| `Sample1_TestImage3` | 32 | 14 | 12 | 2 | 18 | `hex nut ... .017` (`0.4195`, scribbled head), `hex nut ... .003` (`0.2455`) |
| `TestCase2` | 32 | 8 | 6 | 2 | 24 | `Bolts_M8_2` (`0.3394`), `Bolts_M8_1` (`0.3117`) |
| `Synthetic_SanityCheck` | 32 | 14 | 12 | 2 | 18 | `hex nut ... .020` (`0.2662`, Telea-inpainted), `hex nut ... .003` (`0.2455`) |

### Score Distribution & Threshold Justification

Across all 64 visible part evaluations in the 5 dataset images, ensemble scores form a clean bimodal separation:
- **Absent / corrupted / relocated-from-CAD parts (`n=9`)**: `0.0998` to `0.4195` (classical `0.0067–0.4630`, deep `0.2395–0.4013`)
- **Present intact parts (`n=55`)**: `0.5247` to `0.7560` (lowest is `large_washer_5` at `0.5247`)
- **Chosen threshold**: `0.49` sits in the open margin between `0.4195` and `0.5247`.

![Score Distribution](outputs/ps1/score_distribution.png)

### Sample Visual Outputs

| `Sample1_TestImage` (Erased Top-Right Bolt & Washer) | `TestCase2` (2 Missing Top Bolts on Side Cover) |
|---|---|
| ![Sample1_TestImage Overlay](outputs/ps1/Sample1_TestImage/overlay_real.png) | ![TestCase2 Overlay](outputs/ps1/TestCase2/overlay_real.png) |

![TestCase2 4-Panel Comparison](outputs/ps1/TestCase2/comparison_panel.png)

### Problem Statement 2: Location Verification & Misplaced-Part Search (`src/location_check.py`)

Extends PS1 to classify every CAD part into **`PRESENT_CORRECT_LOCATION`**, **`MISPLACED`**, **`ABSENT`**, **`OCCLUDED`**, or **`UNCERTAIN`**:
1. **Expected-ROI Localization & Exclusion Locking**: `PRESENT` parts are segmented via GrabCut (`estimate_real_part_mask`), verified against size-aware centroid tolerances ($\tau_{\text{px}} = \operatorname{clip}(8.0 + 0.14\sqrt{A_{\text{cad}}}, 18, 55)$), and locked in `locked_parts_mask` so they cannot be reused to explain another missing part.
2. **Local Orientation, Boundary & Surface Integrity Checks** (for `PRESENT` parts within centroid tolerance):
   - **Local Rotational Correlation & Orientation Tolerance** (`compute_local_rotational_correlation`): Sweeps `±rot_search_max_deg` (`90°` in `10°` steps) matching CLAHE-enhanced CAD Canny edges against Real gradient magnitude; breaks circular rotational symmetry via CAD shape-mask IoU gating and flags rotated non-symmetric parts exceeding `orientation_tol_deg` (`25.0°`).
   - **Washer / Bolt Boundary Comparison** (`compute_boundary_comparison`): Matches each part's outer contour edge ring locally in Real gradient magnitude (`[-0.45*span, +0.45*span]` / up to `65 px` search, weighted with edge recall & chamfer distance) using a convex-hull enclosure check so enclosed hex nuts do not chase outer washers, while shifted outer washers (such as `large_washer_1` in `Sample1_TestImage2`, `boundary_shift_px = 41.49 px`) are flagged `UNCERTAIN`.
   - **Local Surface Anomaly Detection** (`compute_local_surface_anomaly`): Compares a dilated surround annulus (`11–65 px`) around interior parts against a farther plate reference band (`85–161 px`) in CIE Lab lightness, catching retouch/paint halos (`dL_med >= 22.0` across `>= 40%` of the ring) such as the dark-grey tampered halo around top-right bolt `sv=24` in `Sample1_TestImage2` (`surface_dL_med = 45.0`, `surface_anomaly_detected = True` -> `UNCERTAIN`).
3. **Wider-Assembly Candidate Search**: Unmatched interior parts search inside the assembly foreground (`fg_cov >= 0.85`, excluding locked parts `excl_cov <= 0.20` and expected ROI) using multi-scale gradient-magnitude template matching + salient Lab/gradient contour proposals. By default (`search_exterior_rim: false` in `config.yaml`), exterior-silhouette parts (`_is_exterior_silhouette`, such as `sv=27`) report **`ABSENT`** when missing at their expected CAD corner rather than matching separate bolts protruding along the side rim (set `search_exterior_rim: true` to enable rim protrusion matching). Empty bolt holes, exterior background clutter, and low-appearance matches are rejected (`edge_recall >= 0.50`, `classical >= 0.46`, `deep >= 0.32`).
4. **1-to-1 Hungarian Assignment**: `scipy.optimize.linear_sum_assignment` with `NO_MATCH` dummy columns enforces strict one-to-one identity matching and flags ambiguous or locally corrupted cases as `UNCERTAIN`.
5. **Honest Findings Across Samples (`sv=27`, `Sample1_TestImage2`, `Sample1_TestImage3`)**:
   - **Exterior-edge bolt (`sv=27`, `hex nut ... .003`)**: In CAD (`FG_00.png`), `sv=27` protrudes from the top-left outer corner (`[1244, 889, 1280, 1020]`), where the real photos have only background bedspread (`ps1=0.2455`). With `search_exterior_rim: false`, PS2 classifies `sv=27` as **`ABSENT`** at top-left rather than linking it with the left-middle side bolt.
   - **Top-right bolt/washer tampering (`Sample1_TestImage2`)**: Visual comparison between `BG_00_TestImage2.png` and `FG_00.png` / `BG_00.png` shows the top-right washer (`sv=10`, `large_washer_1`) and bolt (`sv=24`, `hex nut ... .021`) were edited/shifted and surrounded by a dark retouch halo. `compute_boundary_comparison` flags `sv=10` as **`UNCERTAIN`** (`boundary_shift_px = 41.49 px`) and `compute_local_surface_anomaly` flags `sv=24` as **`UNCERTAIN`** (`surface_dL_med = 45.0`), whereas both remain green `PRESENT_CORRECT_LOCATION` on clean `Sample1_BG_00`.
   - **Front-face scribbled bolt (`sv=25`, `hex nut ... .017` in `Sample1_TestImage3`)**: Visual inspection confirms the upper-left front-face bolt head was scribbled/obscured in place (`ps1=0.4195`, `classical=0.4630`), and no extra front-face bolt exists elsewhere (`sv=26` is already locked at bottom-left), so `sv=25` is classified **`UNCERTAIN`**.

#### PS2 Per-Sample Location Summary (`outputs/ps2/location_summary.csv`)

| Sample ID | Total | OK (`PRESENT_CORRECT_LOCATION`) | `MISPLACED` | `ABSENT` | `OCCLUDED` | `UNCERTAIN` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `Sample1_BG_00` | 32 | 12 | 0 | 1 | 18 | 1 | `sv=27` `ABSENT` at top-left corner; `sv=16` small rear nut `UNCERTAIN` (`bnd_shift=56.88 px`) |
| `Sample1_TestImage` | 32 | 10 | 0 | 3 | 18 | 1 | `sv=10`, `sv=24`, `sv=27` `ABSENT`; `sv=16` `UNCERTAIN` |
| `Sample1_TestImage2` | 32 | 10 | 0 | 1 | 18 | 3 | `sv=27` `ABSENT` (top-left); `sv=10` boundary shift (`41.49 px`) & `sv=24` surface anomaly (`dL=45.0`) -> `UNCERTAIN`; `sv=16` `UNCERTAIN` |
| `Sample1_TestImage3` | 32 | 11 | 0 | 1 | 18 | 2 | `sv=25` corrupted in place (`UNCERTAIN`); `sv=27` `ABSENT`; `sv=16` `UNCERTAIN` |
| `TestCase2` | 32 | 5 | 0 | 2 | 24 | 1 | `Bolts_M8_1` & `Bolts_M8_2` empty holes (`ABSENT`); `Bolts_M10_5` (`sv=15`) `UNCERTAIN` (`bnd_shift=23.14 px`) |
| `Synthetic_SanityCheck` | 32 | 11 | 0 | 2 | 18 | 1 | `sv=23` inpainted -> `ABSENT`; `sv=27` `ABSENT`; `sv=16` `UNCERTAIN` |
| `Synthetic_DisplacedBolt` | 32 | 11 | 1 | 1 | 18 | 1 | `sv=23` shifted `(360, -100)` px -> `MISPLACED` (`384.08 px` `above-right`); `sv=27` `ABSENT`; `sv=16` `UNCERTAIN` |

| `Sample1_BG_00` (`sv=27` `ABSENT`, top-right OK) | `Sample1_TestImage2` (`sv=27` `ABSENT`, `sv=10` & `sv=24` `UNCERTAIN`) |
|---|---|
| ![Sample1_BG_00 Location Verification](outputs/ps2/Sample1_BG_00/location_verification.png) | ![Sample1_TestImage2 Location Verification](outputs/ps2/Sample1_TestImage2/location_verification.png) |

#### Automated Validation (`tests/test_location_check.py`)
`python -m pytest -v tests/test_location_check.py`: **14 passed in 44.04s**, covering:
- Correctly positioned parts + uncalibrated check (`calibration_available=False`, `centroid_offset_mm=None`)
- Synthetic translated bolts in 3 directions/distances (`right`, `below-left`, `above`)
- Genuinely missing & occluded parts (including 1-px AA slivers)
- Empty bolt holes, different-shaped distractors, and noisy background rejection
- Multiple missing parts with strict 1-to-1 non-duplicate candidate assignment
- Controlled real-image displacement (`Sample1_BG_00` `sv=23` relocated on front plate)
- Real-image exterior-edge bolt (`Sample1_BG_00` `sv=27`) marked `ABSENT` by default (not mismatched to left-middle rim)
- Standalone `check_part_location()` tolerance flagging
- Local rotational correlation & orientation tolerance on a rotated asymmetric bracket
- Washer/bolt boundary shift detection via outer-contour ring matching
- Local surface anomaly detection on a tampered surround halo
- End-to-end verification on `Sample1_TestImage2` flagging top-right `sv=10` & `sv=24` as `UNCERTAIN` and `sv=27` as `ABSENT` while keeping `Sample1_BG_00` clean

---

## Assumptions, Limitations & Future Improvements

### Assumptions
1. Single-view inspection can only verify parts visible in the CAD camera view (`cleaned_area >= 100` px after `3x3` opening); back-side parts are marked `OCCLUDED`.
2. Real and CAD images are captured from approximately matching viewpoints (or within the planar homography / ECC refinement capture basin).
3. Stencil values in 3-channel BMP masks reside in a single active channel (or uniform grayscale).

### Limitations
1. **No ground-truth labels**: Thresholds (`0.48` classical, `0.40` deep, `0.49` ensemble) were calibrated on score distributions and observed visual cases rather than a large labeled validation split.
2. **Unsupervised GrabCut PoC**: In [`src/location_check.py`](src/location_check.py), GrabCut can bleed on low-contrast grey-on-grey parts (e.g., `Side cover-1` centroid offset `24.43 px`); production deployment requires prompted SAM or a fine-tuned Mask2Former model.
3. **2D-only reasoning**: Cannot detect wrong bolt protrusion depth or flushness without 6-DoF PnP + depth/stereo (detailed in [`docs/architecture.md`](docs/architecture.md)).
4. **DINOv2 material bias**: Unfinetuned DINOv2 responds partly to synthetic CAD material colors (yellow/pink vs. unpainted grey steel), which is why combining it with domain-invariant edge/gradient cues was essential.

### Improvements With More Time
- Integrate **SAM-2** (prompted by aligned CAD boxes/centroids) to replace GrabCut for sharper real-part masks in both presence scoring and PS2 location/dimension checks.
- Generate 10k+ **domain-randomized CAD renders** (BlenderProc) to fine-tune a dedicated CAD-vs-Real patch comparator and fastener classifier (catching wrong-grade M8 vs. M10 bolts).
- Add **6-DoF PnP pose estimation** + **multi-camera fusion** so back-side (`OCCLUDED`) parts are verified across calibrated station views.
