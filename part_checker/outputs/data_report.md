# Data Exploration Report

## 1. Detected Data Folder & Dataset Structure
- **Root data path**: `c:\Users\hp\Downloads\expertz\AI_sample_CAD-20261204T163326Z-1-001\AI_sample_CAD`
- **File naming note**: The dataset uses `BG_00.png` (and `BG_00_TestImage*.png`) for real photos, `FG_00.png` for the CAD rendering, `Mask_00_00.bmp` for the segmentation mask, and `0000.json` for the part-to-stencil mapping (rather than `<ID>_Real.jpeg` / `<ID>_CAD.png` / `<ID>_Mask.png` / `<ID>_PartNamesToPixelMap.json`). Our `io_utils.py` auto-discovers both naming conventions.
- **Discovered samples (5 evaluation cases across 2 base scenes)**:
  1. `Sample1_BG_00` (`AI_sample_CAD/BG_00.png` paired with `FG_00.png`, `Mask_00_00.bmp`, `0000.json`): Physical assembly front view — all 14 CAD-visible parts are present.
  2. `Sample1_TestImage` (`AI_sample_CAD/BG_00_TestImage.png`): Variant of Sample 1 where the top-right bolt (`hex nut style 1 gradeab_iso-7_BRep_1.021`, sv=24) and washer (`large_washer_1`, sv=10) are erased/inpainted.
  3. `Sample1_TestImage2` (`AI_sample_CAD/BG_00_TestImage2.png`): Variant of Sample 1 where the top-right bolt/washer region was modified (72–77% pixel diff inside sv=24 and sv=10, plus 42,829 px on `box` around the washer).
  4. `Sample1_TestImage3` (`AI_sample_CAD/BG_00_TestImage3.png`): Variant of Sample 1 where the top-left bolt (`hex nut style 1 gradeab_iso-7_BRep_1.017`, sv=25) is corrupted/scribbled (80.19% pixel diff).
  5. `TestCase2` (`AI_sample_CAD/TestCase2/BG_00.png` paired with `FG_00.png`, `Mask_00_00.bmp`, `0000.json`): Physical assembly side/cover view — 2 top bolts on `Side cover-1` (`Bolts_M8_1`, sv=31; `Bolts_M8_2`, sv=30) are genuinely missing in the real photo.
- **Missing files**: None of the sample directories are missing required files (`BG_00.png`, `FG_00.png`, `Mask_00_00.bmp`, `0000.json` are all present in both directories). No ground-truth presence/absence label file exists in the dataset.

## 2. Image Sizes, Mask Dtype & Unique Pixel Values
| Sample | Real (`BG_00*.png`) | CAD (`FG_00.png`) | Mask (`Mask_00_00.bmp`) | Mask Channel Layout & Unique Values |
|---|---|---|---|---|
| `Sample1` (`AI_sample_CAD`) | `(3024, 4032, 4)`, `uint8`, alpha=255 | `(3024, 4032, 4)`, `uint8`, alpha=255 | `(3024, 4032, 3)`, `uint8` | BGR channels `(0, 0, StencilValue)` — `R` channel holds `0..32`; 29 non-zero unique values (plus `0` background) |
| `TestCase2` | `(2176, 2902, 4)`, `uint8`, alpha=255 | `(2176, 2902, 4)`, `uint8`, alpha=255 | `(2176, 2902, 3)`, `uint8` | BGR channels `(0, 0, StencilValue)` — `R` channel holds `0..32`; 22 non-zero unique values (plus `0` background) |

## 3. JSON Structure (`0000.json`)
Each `0000.json` maps a mask filename key (`"Mask_00_00.bmp"` in Sample 1, `"0000_00.bmp"` in TestCase2) to a list of 32 part dictionaries:
```json
{
  "Mask_00_00.bmp": [
    {
      "NodeId": 0,
      "Name": "side_cover",
      "StencilValue": 1
    },
    {
      "NodeId": 0,
      "Name": "box",
      "StencilValue": 2
    }
  ]
}
```
Notice that in `TestCase2/0000.json`, the JSON root key is `"0000_00.bmp"` even though the mask file on disk is named `Mask_00_00.bmp`, so loader logic must read the first/any list value rather than matching the exact filename key.

## 4. Resolution, Viewpoint & Alignment
- **Resolution**: Real (`BG_00*.png`), CAD (`FG_00.png`), and Mask (`Mask_00_00.bmp`) share the exact same `(H, W)` resolution per sample (`3024x4032` in Sample 1; `2176x2902` in TestCase2).
- **Viewpoint & Alignment**: Visual overlay of CAD edges (`FG_00.png`) onto the real photos (`BG_00.png`) confirms that the CAD renders and real photos are already captured from nearly the exact same camera viewpoint and are aligned within ~5–15 px (`FG_00` non-black foreground vs `Mask > 0` IoU is `0.9781` in Sample 1 and `0.9985` in TestCase2; raw dilated-15px edge recall is `0.5238` and `0.5233`).
- **Domain gap**: `FG_00.png` is rendered on a pure black background (`[0,0,0]`) with clean blue/pink/yellow CAD materials, whereas `BG_00.png` has cluttered real-world backgrounds (patterned bedspread / room interior), metallic grey painted surfaces, specular reflections, and slight local perspective/pose offset.
- **Why naive ORB fails**: Direct ORB matching between `FG_00.png` and `BG_00.png` yielded only 5–6 RANSAC inliers out of 121–166 matches due to polarity inversion and background clutter. Alignment must therefore default to safe refinement (gradient-based ECC or validated homography that only applies if edge alignment strictly improves and geometric distortion stays bounded).

## 5. Parts per Sample, Occlusion & Mask Anti-Aliasing Discovery
- Both JSON files list **32 parts** (`StencilValue` 1..32).
- **Important mask artifact discovered**: `Mask_00_00.bmp` exhibits **anti-aliasing interpolation** along part boundaries, producing 1-pixel-wide boundary slivers whose interpolated integer RGB values accidentally collide with other `StencilValue` IDs (e.g., `(0 + 2) / 2 = 1` assigns `side_cover` pixels along the outer edge of `box`, and `(0 + 32) / 2 = 16` assigns `Bolts_M10_4` pixels along the edge of `Box` in TestCase2).
- **Smallest raw part area**:
  - `Sample1`: `18` px (`hex nut style 1 gradeab_iso-7_BRep_1.004`, sv=28) — an anti-aliasing boundary artifact (`3x3` morphological opening area = `0`).
  - `TestCase2`: `24` px (`Nuts_M10_4`, sv=11) — also an anti-aliasing boundary artifact (`3x3` opening area = `0`).
- **True visible parts after `3x3` morphological opening (`opened_area > 0`)**:
  - `Sample1`: **14 visible parts**, smallest visible part is `hex nut style 1 gradeab_iso-7_BRep_1.003` (`sv=27`, `3,107` px). The remaining 18 parts are back-side/occluded (`3` have `0` raw pixels; `15` have only 1-px anti-aliasing fringes with `opened_area = 0`).
  - `TestCase2`: **8 visible parts**, smallest visible part is `Bolts_M10_5` (`sv=15`, `4,079` opened px / `4,292` raw px). The remaining 24 parts are occluded (`10` have `0` raw pixels; `14` have only anti-aliasing fringes with `opened_area = 0`).

## 6. Design Decisions Driven by Data Exploration
1. **Mask cleaning**: Extract each part mask `mask == StencilValue`, then apply `3x3` morphological opening (and keep connected components above a small noise floor, e.g., `>= 100` px or configurable `min_visible_pixels`) to reject anti-aliasing boundary slivers and clearly mark occluded/non-visible parts as `OCCLUDED` rather than falsely scoring boundary noise.
2. **Safe alignment**: Because CAD and Real views are already ~98% aligned, `alignment.py` will support `homography` (SIFT/ORB + RANSAC), `ecc` (on smoothed Sobel gradient magnitude), and `auto` (try validated SIFT/ORB, refine with gradient-ECC, and accept a warp only if edge alignment improves and scale/shear remain near-rigid; otherwise keep identity).
3. **Domain-robust scoring**:
   - **Classical (Method A)**: Compare CAD vs Real inside each cleaned part mask using: (i) local edge alignment / chamfer recall (real Canny/Sobel edges matching CAD part edges vs interior texture/gradient energy), (ii) local structure / normalized cross-correlation & gradient-orientation similarity (handles CAD-blue vs Real-grey color shift!), (iii) local foreground-vs-surrounding contrast (detects erased bolts where the region becomes flat grey paint matching the surrounding `box`!), and (iv) SSIM on luminance-normalized patches.
   - **Deep features (Method B)**: Use `facebook/dinov2-small` (or `openai/clip-vit-base-patch32` fallback) on cropped tight bounding boxes around each part (with context padding!) in both Real and CAD images, pooling patch tokens inside the part mask (for DINOv2 spatial patch tokens!) and comparing Real vs CAD cosine similarity AND Real part vs local surrounding background contrast.
   - **Ensemble**: Weighted combination of Method A and Method B scores, calibrated transparently against score distributions and validated on both `TestCase2` (real missing bolts) and synthetic/variant test images (`BG_00_TestImage*.png` + our own synthetic erasure test).
