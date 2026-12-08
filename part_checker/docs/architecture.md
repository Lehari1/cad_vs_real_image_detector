# System Architecture: Part Location & Dimensional Verification (CAD vs. Real)

## 1. Overview
While Problem Statement 1 determines **whether** each CAD part is `PRESENT` or `ABSENT` in a physical assembly photo, **Problem Statement 2** verifies that every `PRESENT` part is installed in the **correct location, orientation, and physical dimensions** relative to the digital CAD specification.

This document specifies an end-to-end, production-ready computer vision architecture extending `part_checker`, alongside a working proof-of-concept in [`src/location_check.py`](../src/location_check.py).

---

## 2. End-to-End Pipeline Diagram

```mermaid
flowchart TD
    A["Image Acquisition & Calibration (Intrinsics K, Scale mm/px)"] --> B["CAD-to-Image Registration (PnP / Homography + Edge Refinement)"]
    C["3D CAD Assembly & Per-Part Metadata"] --> B
    B --> D["Projected Per-Part CAD Masks & 2D/3D Priors"]
    A --> E["Real-Image Instance Segmentation (Prompted SAM / Mask2Former)"]
    D --> E
    D --> F["Part-Wise Comparison Engine"]
    E --> F
    F --> G["Presence Check (DINOv2 + Classical Ensemble)"]
    F --> H["Location Check (Centroid, BBox, Orientation, IoU)"]
    F --> I["Dimension Check (Calibrated Length, Width, Area in mm)"]
    G --> J["Decision & Tolerance Engine"]
    H --> J
    I --> J
    J --> K["Inspection Report (JSON, CSV, Overlay Visuals, MES Alert)"]
```

---

## 3. Core Pipeline Stages

### 3.1 Image Acquisition & Camera Calibration
- **Intrinsic Calibration**: Offline calibration with a ChArUco or checkerboard target estimates the camera matrix $K$ and radial/tangential distortion coefficients $(k_1, k_2, p_1, p_2, k_3)$. Every incoming image is undistorted prior to geometric measurement so straight assembly edges remain straight across the field of view.
- **Extrinsic / Scale Calibration**:
  - **2D Planar Fixture**: When inspected parts lie on a known fixture plane (e.g., the box face or mounting cover), a known reference object or AprilTag/ChArUco fiducial on the fixture yields a metric homography $H_{\text{px}\to\text{mm}}$ directly mapping pixel coordinates to millimeters.
  - **3D / Multi-View / Depth**: For assemblies with protruding bolts, recessed nuts, and slanted plates at varying depths, known CAD dimensions + PnP camera pose (or an RGB-D / structured-light stereo sensor) recover per-part metric depth $Z_i$, giving local scale $\text{mm/px}_i = Z_i / f$.
- **Lighting Control**: Diffuse ring or dome illumination minimizes harsh metallic specular highlights (observed on the unpainted/grey hex bolts in `BG_00.png`) and reduces shadow-induced mask bleeding.

### 3.2 CAD-to-Image Registration
1. **Coarse Pose / Viewpoint Identification**:
   - Match the real photo against a bank of rendered CAD canonical viewpoints (or an image-retrieval embedding using DINOv2 CLS tokens) to select the closest camera view.
2. **6-DoF Camera Pose Estimation (PnP)**:
   - Extract 2D–3D correspondences between real image keypoints/edges and known 3D CAD surface landmarks (e.g., box corners, slot ends, bolt hole centers).
   - Solve Perspective-n-Point (`cv2.solvePnPRansac`) using calibrated $K$ to estimate rotation $R$ and translation $t$.
3. **Fine Edge / Silhouette Refinement**:
   - Render the CAD Z-buffer, silhouette edges, and per-part stencil masks at $(R, t)$.
   - Refine $(R, t)$ via gradient-magnitude ECC (for near-aligned views, as implemented in [`src/alignment.py`](../src/alignment.py)) or Levenberg–Marquardt optimization on Chamfer edge distance.
   - **Why this matters**: As seen in our dataset, raw CAD-to-Real misalignment of even 5–15 px shifts small fasteners (`Bolts_M10_1`, `M8_nuts_3`, `3,107–6,476` px) enough to reduce IoU unless alignment is tightened first.

### 3.3 Per-Part Segmentation of the Real Image
Comparing location and dimensions requires an accurate **observed mask** $M_{\text{real}, i}$ in the physical image (not just the CAD mask):
- **Promptable Foundation Segmentation (SAM / SAM-2)**:
  - Use the projected CAD part bounding box and eroded interior centroid points as geometric prompts to SAM, producing crisp real-image part boundaries even under lighting shifts.
  - Use eroded surrounding `box`/`Side cover` points as negative prompts to prevent mask leakage onto the mounting plate.
- **Supervised Instance Segmentation (Mask2Former / YOLOv8-Seg)**:
  - For fixed product lines with high throughput, a fine-tuned Mask2Former model predicts semantic class + instance masks directly, then matches instances to CAD parts via Hungarian assignment on centroid distance and projected mask IoU.
- **PoC Fallback**: [`src/location_check.py`](../src/location_check.py) implements an unsupervised GrabCut fallback initialized from eroded CAD foreground and dilated background rings, running on CPU with zero extra model weights.

### 3.4 Part-Wise Location Verification
For every `PRESENT` part $i$, compare its segmented real mask $M_{\text{real}, i}$ against the aligned/projected CAD mask $M_{\text{cad}, i}$:

| Metric | Definition | Typical Tolerance | Failure Mode Detected |
|---|---|---|---|
| **Mask IoU** | $\frac{\|M_{\text{real},i} \cap M_{\text{cad},i}\|}{\|M_{\text{real},i} \cup M_{\text{cad},i}\|}$ | $\ge 0.70$ (large parts), $\ge 0.55$ (small fasteners) | Shifted, wrong-size, or partially seated part |
| **Centroid Offset** | $\|\mathbf{c}_{\text{real},i} - \mathbf{c}_{\text{cad},i}\|_2$ | $\le 2.0\text{ mm}$ (or $\le 15\text{–}25\text{ px}$) | Misaligned hole, bent bracket, loose stud |
| **Bounding Box Shift / IoU** | Axis-aligned or oriented bbox IoU & $(\Delta x, \Delta y)$ | $\Delta x, \Delta y \le 2.0\text{ mm}$ | Lateral assembly offset |
| **Orientation Error ($\Delta \theta$)** | Angle between major principal axes (image moments / `minAreaRect`) | $\le 5^\circ$ (plates/brackets); N/A for symmetric washers | Rotated plate or misaligned hex/slot bracket |

*Note on symmetry*: Circular washers (`large_washer_*`) and hex bolts (`Bolts_M8_*`) are rotationally invariant modulo $360^\circ$ or $60^\circ$, so orientation checks should be disabled or reduced modulo symmetry order for fasteners.

### 3.5 Dimension Verification
1. **Metric Conversion**:
   - Undistort mask contour points via `cv2.undistortPoints` and project onto the part's plane (from PnP pose $(R, t)$ and CAD plane normal) or scale using the calibrated depth $Z_i$.
2. **Geometric Primitives & Sub-Pixel Measurement**:
   - Fit CAD-informed primitives to real sub-pixel Canny/Steger edges inside a narrow band around $M_{\text{real}, i}$:
     - **Plates / Boxes**: Minimum-area rotated rectangle $(W_{\text{real}}, H_{\text{real}})$ and edge-to-edge caliper distance.
     - **Washers / Holes**: Least-squares circle/ellipse fit $(D_{\text{outer}}, D_{\text{inner}})$.
     - **Hex Bolts / Nuts**: Inscribed circle diameter (wrench size, e.g., M8 vs M10) and projected area $A_{\text{real}}$.
3. **Tolerance Evaluation**:
   - Flag dimensional non-conformance when $|\Delta L| > \tau_L$ (e.g., $\pm 0.5\text{ mm}$ or $\pm 3\%$) or area ratio $A_{\text{real}} / A_{\text{cad}} \notin [0.80, 1.20]$, catching wrong fastener grades (e.g., M8 bolt installed in an M10 position).

---

## 4. Handling Real-World Challenges

| Challenge | Impact | Mitigation Strategy |
|---|---|---|
| **Occlusion & Self-Occlusion** | Back-side nuts/washers are invisible (`0` px) or produce 1-px anti-aliasing mask fringes (observed in `Mask_00_00.bmp`) | Filter anti-aliasing slivers via morphological opening; mark occluded CAD parts `OCCLUDED` rather than scoring noise; use multi-camera views for full 360° coverage |
| **Lighting & Specular Glare** | Metallic bolts reflect highlights that break raw RGB thresholds and cause GrabCut leakage | Polarized ring lighting + camera polarizer; luminance-normalized gradients, Lab color space, and DINOv2 features |
| **Viewpoint & Perspective Distortion** | Oblique camera angles foreshorten parts and shift apparent centroids of protruding 3D bolts | Full 6-DoF PnP pose estimation + Z-buffer CAD rendering at the true viewpoint instead of 2D planar warping |
| **CAD-to-Real Domain Gap** | CAD renders have flat synthetic colors and black backgrounds vs. textured real metal and cluttered backgrounds | Use pretrained self-supervised backbones (DINOv2), edge/gradient descriptors, and domain-randomized synthetic training |

---

## 5. Architectural Trade-offs: Classical vs. Deep Learning vs. Hybrid vs. 3D

| Paradigm | Strengths | Weaknesses | Recommended Role |
|---|---|---|---|
| **Classical CV** (Edges, NCC, Sub-pixel Calipers, GrabCut) | Interpretable, fast on CPU, zero training data, sub-pixel edge precision | Sensitive to background clutter, shadows, and severe domain/lighting shifts | Fine geometric edge alignment and sub-pixel dimensional caliper measurement |
| **Deep Learning** (DINOv2 + Fine-tuned SAM / Mask2Former) | Highly robust to domain gap, textures, and lighting; strong semantic discrimination | Requires GPU for low latency; segmentation masks can blur sharp edges by 1–2 px | Part presence classification and coarse real-image part segmentation |
| **Hybrid (Recommended)** | Combines DINOv2/SAM semantic robustness with PnP geometry & sub-pixel edge calipers | Slightly higher pipeline orchestration complexity | **Best fit for 2D/2.5D factory visual inspection** |
| **Full 3D (RGB-D / Structured Light + Point-Cloud ICP)** | True metric 3D $(X, Y, Z)$ dimensions immune to perspective/lighting; detects flushness & Z-protrusion | Higher hardware cost; shiny metal causes depth dropouts on ToF/active stereo | Best when Z-height tolerance (e.g., bolt seating depth, flushness) is critical |

---

## 6. Training & Data Strategy (Scaling Without Manual Labeling)
1. **Synthetic Data Generation from CAD**:
   - Use BlenderProc / NVIDIA Isaac Sim with the exact assembly CAD models to render 10,000+ images with automatic per-part pixel masks, bounding boxes, and 6-DoF poses.
   - Simulate defect modes synthetically: randomly drop fasteners, swap M8/M10 bolts, shift/rotate brackets, and vary surface paint/anodization.
2. **Domain Randomization**:
   - Randomize HDRI lighting, metallic roughness, paint color/scratches, camera intrinsics/pose jitter, sensor noise, and real cluttered backgrounds (like table/cloth/workbench textures).
3. **Fine-Tuning**:
   - Fine-tune a lightweight SAM adapter (or Mask2Former) on synthetic + a small real calibration set (50–100 annotated real photos) using focal + Dice loss.
4. **Active Learning Loop**:
   - In production, log any part whose ensemble score or IoU falls within an uncertainty band around the threshold, queue it for quick operator verification, and feed confirmed edge cases back into nightly fine-tuning.

---

## 7. Evaluation Metrics, Failure Modes & Production Scalability

### Metrics
- **Presence**: Precision, Recall, F1-score per part class (with special focus on **Recall of ABSENT/defective parts**, since missed missing-bolt defects are costly).
- **Location**: Mean IoU (mIoU), Centroid Euclidean Error (mean & 95th percentile in mm), Orientation MAE ($^\circ$).
- **Dimension**: Dimensional MAE / MAPE (mm and %), Pass/Fail confusion matrix against CMM ground truth.

### Key Failure Modes
- **Wrong-grade fastener in same hole** (e.g., M8 vs. M10): Presence detector sees *a* bolt; requires dimensional diameter check or fine-grained classifier.
- **Mask bleed on low-contrast paint**: Grey bolts on identical grey paint cause unsupervised GrabCut to bleed into the plate (mitigated by fine-tuned SAM + edge snapping).
- **Anti-aliased CAD stencil masks**: Boundary pixel averaging produces false tiny part masks unless filtered morphologically.

### Production Line Scalability
- **Latency Budget**: Typical takt time is 0.5–2.0 s per assembly. Running TensorRT-optimized DINOv2-small + MobileSAM/FastSAM in batched ONNX/FP16 on an industrial edge GPU (e.g., NVIDIA Jetson Orin or RTX A4000) achieves < 150 ms per view for 15–30 parts.
- **Multi-View Fixtures**: Mount 4–6 synchronized cameras around the station so back-side parts (occluded in a single view) are inspected in parallel, aggregating per-part presence/location across views via 3D CAD NodeIds.
- **Observability**: Track per-station score drift, alignment residual error, and lighting intensity histograms in Prometheus/Grafana to trigger recalibration alerts if a camera is bumped.

---

## 8. Implemented PS2 Location & Relocation System (`src/location_check.py`)
In addition to the long-term production design above, `part_checker/` includes an implemented, CPU-runnable Problem Statement 2 location-verification and misplaced-component detection pipeline in [`src/location_check.py`](../src/location_check.py) integrated into [`main.py`](../main.py):

1. **Expected Component Extraction (`extract_expected_components`)**:
   - Reads the aligned CAD stencil mask and JSON part metadata, strips 1-px anti-aliasing boundary slivers via `3x3` morphological opening, and extracts per-component bounding boxes, centroids, areas, size normalizers ($\sqrt{A}$), and assembly diagonal in Real-image coordinates.
   - Occluded or back-side components (`not visible_in_cad`) are immediately classified `OCCLUDED`.
2. **Expected-ROI Localization & Exclusion Locking**:
   - Components verified as `PRESENT` by PS1 are segmented locally via `estimate_real_part_mask` (GrabCut initialized from eroded/dilated CAD masks) and evaluated against a **part-size-aware tolerance**:
     $$\tau_{\text{px}} = \operatorname{clip}\!\left(\tau_{\text{align}} + \alpha \sqrt{A_{\text{cad}}},\; \tau_{\min},\; \tau_{\max}\right)$$
   - Verified `PRESENT_CORRECT_LOCATION` components lock their spatial masks (`locked_parts_mask`) so they cannot be reused to falsely explain another missing component.
3. **Wider-Assembly Candidate Search (`search_candidates_outside_expected`)**:
   - Missing/unmatched components search inside the Real assembly foreground (`fg_cov >= 0.85`), excluding already-locked localized components (`excl_cov <= 0.20`) and the part's own expected ROI.
   - Combines **multi-scale Sobel gradient-magnitude template matching** (`0.88x`, `1.0x`, `1.12x` via `TM_CCOEFF_NORMED`) with **salient Lab/gradient contour proposals**, then verifies each candidate using classical edge/gradient/contrast cues (`edge_recall >= 0.50`, `classical >= 0.46`), `deep_score >= 0.32` (when DINOv2 is enabled), and GrabCut area consistency (`0.35 <= area_ratio <= 2.30`) to reject empty bolt holes and flat plate texture.
4. **One-to-One Global Matching (`scipy.optimize.linear_sum_assignment`)**:
   - Spatial NMS merges duplicate candidate boxes across missing components.
   - An augmented Hungarian cost matrix (appearance similarity, centered mask/Hu-moment shape similarity, log-area penalty, mild spatial distance penalty, plus per-part `NO_MATCH` dummy columns) enforces strict 1-to-1 assignment and flags ambiguous identities as `UNCERTAIN`.
5. **5-Class Decision Hierarchy & Outputs**:
   - Classifies every CAD component into `PRESENT_CORRECT_LOCATION`, `MISPLACED`, `ABSENT`, `OCCLUDED`, or `UNCERTAIN`, reporting pixel displacement (`dx_px`, `dy_px`, `euclidean_offset_px`, `direction`, relative normalized offsets, `iou`, and `calibration_available=False` unless `--px-per-mm` is supplied).
   - Saves `outputs/<sample_id>/location_results.json`, `outputs/location_summary.csv`, and side-by-side `outputs/<sample_id>/location_verification.png` panels with expected (blue), OK (green), misplaced (orange + displacement arrow), absent (red), and uncertain (yellow) overlays.
   - Validated by 9 automated tests in [`tests/test_location_check.py`](../tests/test_location_check.py).
