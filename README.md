# PointLabel

**PointLabel** is a semi-automatic 3D point cloud semantic annotation tool built with PyQt5. Starting from **v2.0.0** it uses a **generative image-editing model** (OpenAI `gpt-image-1.5`) as the primary 2D segmenter, with SAM demoted to *local repair only*. The 2D → 3D lifting stage combines depth-weighted mask fusion (DWVF), CRF refinement, and NAMF multi-camera consensus to produce SemanticKITTI-style point-cloud labels with drastically less manual clicking.

---

## What's New in v3.0.0

- **Multi-frame 2D/3D Segment.** Both `2D Segment` and `LiDAR Segment` buttons now offer a *Single / Multi* mode dialog. Multi mode processes all subsequent frames in the sequence: each anchor frame generates a mask, SAM 2 propagates it to the next N frames, then the loop advances. A progress dialog shows `[done/total]` and supports cancellation.
- **SAM 2 Temporal Propagation.** `services/temporal_propagator.py` wraps SAM 2 video-mode inference to propagate the anchor mask forward across frames. `sam2/` is integrated as a git submodule.
- **SAM Batch Repair Mode.** In Repair Mask, a new *Batch* sub-mode lets you scatter multiple label-coloured seed points across a frame and run SAM in one shot with `Apply`, rather than one-at-a-time live inference.
- **QGraphicsView Image Viewer.** The image panel (`imageFrame` + `image_label`) is replaced by `_ImageView(QGraphicsView)`. Zoom is instant (`setTransform` — no pixmap rescaling), drag uses built-in `ScrollHandDrag`, annotation dots are `QGraphicsEllipseItem`, and click coordinates use `mapToScene()` instead of 20 lines of manual offset math.
- **GroundingDINO removed.** The `GroundingDINO/` vendored package and `services/auto_annotator.py` have been deleted; the *Auto Annotate* button is disabled.
- **UI cleanup.** *Open File* button and menu item removed; *Load Annotations* menu item removed. Use *Open Dir* to load a sequence.
- **Class rename**: `ScatterLabel` → `PointLabel` throughout.

## What's New in v2.0.0

- **Generative 2D Segmentation replaces click-SAM as the main tool.** A single click on `2D Segment` sends the frame + a strict prompt to `gpt-image-1.5` and returns a full-frame color-coded semantic mask. Manual labeling collapses to *fixing what the model got wrong* via the v1.1 repair toolbar (SAM is now a **local corrector**, not a primary annotator).
  - The prompt is built from your `scatter_label.yaml` palette and enforces:
    - Keep the original composition, perspective, and shapes; render flat solid-color blocks (no photographic texture, no shadows/lighting).
    - Use **only** the listed `name → RGB` pairs; unlisted or uncertain pixels → `unlabeled (0,0,0)`.
    - **Anti-hallucination clause**: the listed class list is an *allowed vocabulary*, not a checklist — if a class isn't visible in the input, it must not appear in the output.
    - A **presence-filter** pass (`gpt-5.4` vision) first prunes the label vocabulary to classes actually visible, then partitions them into small groups (default `group_size=3`) so each generation call only has to place a handful of classes at a time.
- **Split 2D / 3D Segment buttons.** The old one-shot `LiDAR Segment` is now two explicit steps: `2D Segment` (generative + repair) → `LiDAR Segment` (projection + CRF + NAMF fusion → 3D `.npy` + `.ply`). Raw class-id maps persist as `seg2d_raw.npy` between the two.
- **DWVF — Depth-Weighted Visibility Fusion.** When the generative backend returns multiple candidate mask groups, per-pixel winner is chosen by argmax of `binary_mask * (1 / depth)`, so *closer* objects correctly occlude *farther* ones. Falls back to priority-cid merge if depth projection fails.
- **Dual PointCloud view & Visible Files dock.** `main_window` layout was rewritten: two GL point-cloud widgets side-by-side (before/after fusion) plus a Visible-Files dock that browses `<Visible>/<seq>/<cam>/<stem>/` and shows every debug artifact.
- **Depth-visualization export.** New `Export depth rainbow PNG + overlay` toggle (Settings → Experiment) writes the DWVF depth map used for sorting as `depth_rainbow.png` (`COLORMAP_TURBO`) + `depth_overlay.png` (alpha-blended over the RGB frame) into the Visible folder. Debug-only, never registered in the index.
- **Settings → Experiment page** consolidates the new switches: `Use DWVF`, `Export depth vis`, plus the live overlay α slider from v1.1.
- **DatasetIndex extensions.** New tables/methods for `seg2d_raw` (raw class-id `.npy`) and `gen_dir` (generative output folder) — see [AGENTS.md](AGENTS.md) for the full API.

## What's New in v1.1.0

- **Repair Mask Toolbar** — Floating dock toolbar for fixing 2D segmentation errors after running `LiDAR Segment`.
  - **Selection tools**: Rectangle / Lasso to mark a region of interest.
  - **Repair tools**:
    - *Clear* — wipe labels inside the selection.
    - *Assign* — fill the selection with the currently active label.
    - *SAM* — refine the boundary inside the selection with click-based SAM (left = positive, right = negative; click an existing dot to remove it).
  - *Commit* writes back the edited `.npy` (with a `.npy.bak` backup); *Rollback* restores the original; *Exit* leaves repair mode.
- **Raw 2D Label Persistence** — `LiDAR Segment` now also saves the raw class-id map as `.npy` and registers it via `DatasetIndex.upsert_seg2d_raw`, so the repair tool can load and edit it.
- **Overlay Alpha Slider** — `Settings → Parameters` adds a live α slider for the segmentation overlay; the main image refreshes in real time.
- **SAM Image Cache** — `SAMWrapper.set_image_cached` avoids redundant `predictor.set_image` calls during repeated SAM clicks on the same frame.

---

## Features

- **Generative 2D Segmentation** *(v2.0.0, primary)* — One click sends the frame + a strict palette prompt to a generative image-edit model (`gpt-image-1.5`), which returns a full-frame flat-color semantic mask. Vocabulary is pre-pruned by a vision presence-filter and split into small groups for reliability.
- **Repair Toolbar with SAM** *(v1.1)* — Fix the generative mask locally with Rectangle/Lasso + Clear / Assign / SAM-click; commit writes `.npy` with a `.npy.bak` backup.
- **DWVF — Depth-Weighted Visibility Fusion** *(v2.0.0)* — Multi-group masks are merged per-pixel by argmax of `1 / depth`, so closer objects win over farther ones.
- **Grounding DINO Auto-Annotation** — Open-vocabulary detection generates scatter-point seeds from class names.
- **Optical Flow Propagation** — GMFlow propagates scatter labels across consecutive frames.
- **2D → 3D Label Lifting** — Projects 2D masks onto LiDAR using calibration; explicit `2D Segment` → `LiDAR Segment` split (v2.0.0).
- **NAMF Label Fusion** — Neighborhood-Assisted Majority Fusion resolves multi-camera conflicts via cKDTree voting.
- **CRF Refinement** — Dense CRF post-processing improves label boundary quality using depth and visibility.
- **Multi-Camera Support** — `image_0` ~ `image_5` with per-camera calibration (`Pk`, `Trk`).
- **Dual PointCloud View + Visible Files dock** *(v2.0.0)* — Side-by-side before/after 3D views plus one-click browsing of every debug artifact.
- **Debug Depth Export** *(v2.0.0)* — Rainbow PNG + alpha overlay of the DWVF depth map, toggleable in Settings → Experiment.
- **SemanticKITTI Compatible** — velodyne `.bin`, `calib.txt`, label `.npy`; PLY export for 3D review.

---

## Architecture Overview

```
ScatterLabel/
├── app.py                  # Entry point — config loading & QApplication init
├── main_window.py          # Main QMainWindow (ScatterLabel class)
├── core/
│   ├── config.py           # ParameterConfig, LabelConfig (YAML loaders)
│   └── geometry.py         # Calibration reading, frustum filtering, projection
├── services/
│   ├── image_seg.py        # SAMWrapper — SAM inference (used for repair)
│   ├── mask_generator.py   # v2.0.0 — generative 2D backend + presence filter + prompt
│   ├── gen_semantic.py     # v2.0.0 — wraps MaskGenerator, DWVF merge, visible_subdir
│   ├── semantic.py         # SemanticPipeline — run_2d (generative + depth-vis) / run_3d (CRF + NAMF)
│   ├── repair_session.py   # v1.1 — in-memory editor for seg2d_raw .npy
│   ├── optical_flow.py     # GMFlow inference & scatter-point propagation
│   ├── label_fuser.py      # NAMFLabelFuser — multi-camera label fusion
│   ├── def_function.py     # Helper functions
│   └── dataset_index.py    # DatasetIndex — SQLite index (json/seg/seg2d_raw/seg3d/gen_dir)
├── CRF/
│   ├── projector.py        # PointCloudProjector — 3D→2D depth/visibility
│   ├── crf_refiner.py      # CRFRefiner — pydensecrf wrapper
│   └── depth_map_utils.py  # Depth map utilities
├── external/
│   ├── sam_adapter.py      # SAM model loading
│   ├── gmflow_adapter.py   # GMFlow model loading & flow utilities
│   ├── gmflow/             # GMFlow source (transformer-based optical flow)
│   └── segment_anything/   # SAM source
├── GroundingDINO/          # Grounding DINO source (open-vocabulary detection)
├── ui/
│   ├── widgets.py          # PointCloudWidget (dual), ImageSegWidget, ToolTip
│   ├── repair_toolbar.py   # v1.1 — floating repair dock (Rect/Lasso + Clear/Assign/SAM)
│   ├── layouts.py          # FlowLayout
│   └── qss/                # Qt stylesheets
├── visualization/
│   └── visualize.py        # point2cam_label, labeled_point2ply
├── dialogs/
│   ├── label_dialog.py     # Label assignment dialog
│   └── settings_dialog.py  # Parameter settings dialog
├── io/
│   └── files.py            # File I/O utilities
├── config/
│   ├── path_config.yaml    # Runtime paths & model/pipeline parameters
│   └── scatter_label.yaml  # Semantic label definitions (id, name, color)
└── checkpoint/
    ├── sam_vit_b_01ec64.pth
    ├── gmflow_sintel-0c07dcb3.pth
    ├── groundingdino_swint_ogc.pth
    ├── GroundingDINO_SwinT_OGC.py
    └── bert-base-uncased/          # BERT text encoder (local)
```

---

## Data Flow (v2.0.0)

```
                    ┌─── Stage 1: 2D Segment ───┐
Open image ─▶ [2D Segment button]
                          │
                          ▼
      PointCloudProjector.project(image, velodyne)
          → depth_map (completed, DWVF sorting key)
          → [optional] depth_rainbow.png + depth_overlay.png
                          │
                          ▼
      OpenAI Vision presence-filter (gpt-5.4)
          → visible classes + grouped vocabulary
                          │
                          ▼
      OpenAI Image-Edit backend (gpt-image-1.5)
          → N candidate mask groups (flat-color)
                          │
                          ▼
      DWVF merge (argmax over 1/depth)  or  priority-cid fallback
          → merged class-id map [1,H,W] uint8
                          │
                          ▼
      Write   seg2d_raw.npy   → DatasetIndex.upsert_seg2d_raw
              seg_vis.png     → DatasetIndex.upsert_seg
              gen_dir/*.png   → DatasetIndex.upsert_gen_dir

                    ── [Optional] Repair Toolbar ──
      Rect/Lasso select → Clear / Assign / SAM refine → Commit (.npy + .npy.bak)

                    ┌─── Stage 2: LiDAR Segment ───┐
                                    │
                                    ▼
      Read seg2d_raw + velodyne .bin + calib
                                    │
                                    ▼
      PointCloudProjector.project → depth + visibility masks
      map_pointcloud_to_image     → pixel-point correspondence
      Sample class-id per point from seg2d_raw
      CRFRefiner.fill_only_unlabeled → boundary polish
      NAMFLabelFuser.fuse           → multi-camera consensus (cKDTree vote)
                                    │
                                    ▼
      Output
        → label_3D/<stem>.npy   (per-point semantic labels)
        → label_2D/<stem>.png   (projected label visualization)
        → <stem>.ply            (colored point cloud for 3D review)
```

> **Optional pre-steps** (unchanged from v1.x): Grounding DINO auto-annotation for scatter seeds, GMFlow optical-flow propagation across adjacent frames.

---

## Requirements

### Environment

- Python 3.10
- CUDA 11.8
- conda environment
- **OpenAI API access** *(v2.0.0)* — the generative 2D backend calls `gpt-image-1.5` and `gpt-5.4` via the `openai` SDK. Set `OPENAI_API_KEY` before launch. If you cannot reach OpenAI, disable the backend and rely on the v1.1 SAM + repair workflow.

### Install Dependencies

```bash
# 1. Create and activate conda environment
conda create -n ScatterLabel python=3.10 -y
conda activate ScatterLabel

# 2. Install PyTorch with CUDA 11.8 (match your CUDA version)
#    Option A: pip (requires international network access)
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 torchaudio==2.0.2+cu118 \
    --extra-index-url https://download.pytorch.org/whl/cu118

#    Option B: Offline install (recommended for China mainland)
#    Download whl files from https://download.pytorch.org/whl/cu118 then:
#    pip install torch-2.0.1+cu118-*.whl torchvision-0.15.2+cu118-*.whl torchaudio-2.0.2+cu118-*.whl

# 3. Install setuptools compatible version (required for GroundingDINO build)
pip install "setuptools<70"

# 4. Install remaining dependencies
pip install -r requirements.txt

# 5. Install pydensecrf from source (required for CRF refinement)
pip install git+https://github.com/lucasb-eyer/pydensecrf.git

# 6. Install Grounding DINO from source
cd GroundingDINO && pip install -e . --no-build-isolation && cd ..

# 7. Download bert-base-uncased locally (for Grounding DINO text encoder)
#    Option A: Using huggingface mirror (China mainland)
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download bert-base-uncased \
    --local-dir checkpoint/bert-base-uncased

#    Option B: Manual download from https://huggingface.co/google-bert/bert-base-uncased
#    Place config.json, vocab.txt, tokenizer.json, model.safetensors in checkpoint/bert-base-uncased/
```

### Download Model Checkpoints

| Model | File | Source |
|-------|------|--------|
| SAM ViT-B | `checkpoint/sam_vit_b_01ec64.pth` | [Meta AI](https://github.com/facebookresearch/segment-anything) |
| GMFlow Sintel | `checkpoint/gmflow_sintel-0c07dcb3.pth` | [haofeixu/gmflow](https://github.com/haofeixu/gmflow) |
| Grounding DINO SwinT | `checkpoint/groundingdino_swint_ogc.pth` | [IDEA-Research](https://github.com/IDEA-Research/GroundingDINO) |
| BERT base uncased | `checkpoint/bert-base-uncased/` | [Hugging Face](https://huggingface.co/google-bert/bert-base-uncased) |

Place all files in the `checkpoint/` directory.

---

## Configuration

Edit `config/path_config.yaml` to set your dataset and checkpoint paths:

```yaml
# GPU settings
gpu: [0]
device: cuda

# SAM checkpoints
sam_checkpoint: /path/to/checkpoint/sam_vit_b_01ec64.pth
model_type: vit_b

# GMFlow checkpoint
gmflow_checkpoint: /path/to/checkpoint/gmflow_sintel-0c07dcb3.pth

# Grounding DINO (auto-annotation)
gdino_config: /path/to/checkpoint/GroundingDINO_SwinT_OGC.py
gdino_checkpoint: /path/to/checkpoint/groundingdino_swint_ogc.pth
auto_anno_box_thresh: 0.35
auto_anno_text_thresh: 0.25
auto_anno_max_points: 3

# Dataset paths
scatter_label: /path/to/dataset/scatter_label
labels_3D: /path/to/dataset/label_3D
label_2D: /path/to/dataset/label_2D
calib: /path/to/dataset/calib.txt
optical_path: /path/to/gm_flow_output
visible: /path/to/dataset/Visible          # v2.0.0 — generative output + debug artifacts

# v2.0.0 — Mask fusion & debug
use_dwvf: true                             # Depth-Weighted Visibility Fusion
export_depth_vis: true                     # write depth_rainbow.png + depth_overlay.png

# v2.0.0 — Generative 2D segmentation
generative:
  backend:
    name: openai
    model: gpt-image-1.5                   # image-edit backend
    quality: high
    input_fidelity: high
  presence:
    name: openai_vision
    model: gpt-5.4                         # class-presence + grouping
    max_image_side: 1024
  group_size: 3                            # classes per generation call
  max_overlap: 1                           # allow this many classes to repeat across groups
  max_workers: 4                           # parallel generation calls
  save_raw: false
  use_proxy: true                          # use proxy RGB palette for cleaner model output
```

> **API key**: set `OPENAI_API_KEY` in your shell environment before launching the app.
>
> **Model IDs**: the values above (`gpt-image-1.5`, `gpt-5.4`) reflect the defaults in this repo's `path_config.yaml`. Substitute the OpenAI models actually available to you (for example the publicly released `gpt-image-1` and `gpt-4o`).

Edit `config/scatter_label.yaml` to define your semantic label set (compatible with SemanticKITTI):

```yaml
labels:
  - id: 0
    name: unlabeled
    color: [0, 0, 0]
  - id: 1
    name: car
    color: [100, 150, 245]
  # ...
```

> **Note:** The `text_encoder_type` in `checkpoint/GroundingDINO_SwinT_OGC.py` must point to the local `bert-base-uncased` directory to avoid network access issues.

---

## Usage

```bash
conda activate ScatterLabel
cd /home/admin625/Project
python -m PointLabel.app
```

### Annotation Workflow (v2.0.0)

The recommended flow is *generate → repair → lift*:

1. **Open Directory** — `File → Open Dir` to load a SemanticKITTI-style sequence.
2. **Select Image** — Browse frames in the left file panel.
3. **2D Segment** — Click the `2D Segment` button (or `Tools → 2D Segment`). The presence-filter (`gpt-5.4`) prunes the class vocabulary; the image-edit model (`gpt-image-1.5`) generates N mask groups; DWVF merges them using the projected depth. Results land in `<Visible>/<seq>/<cam>/<stem>/` and `seg2d_raw.npy` is registered in the index.
4. **Repair Mask** *(optional but usually needed)* — `Tools → Repair Mask` opens the floating toolbar. Use Rect/Lasso to select a region, then Clear / Assign / SAM-refine; **Commit** persists the edit (with `.npy.bak`) or **Rollback** discards it.
5. **LiDAR Segment** — Click the `LiDAR Segment` button. Reads `seg2d_raw`, projects to 3D, runs CRF + NAMF fusion, writes `label_3D/*.npy`, `label_2D/*.png`, and a colored `.ply`.
6. **Auto Annotate** *(optional)* — Use Grounding DINO for scatter-point seeds on frames where the generative model needs a hint.
7. **Propagate with Optical Flow** *(optional)* — `Tools → Optical Flow` propagates scatter points to neighboring frames via GMFlow.
8. **Inspect Debug Artifacts** *(v2.0.0)* — Use the Visible Files dock to browse `depth_rainbow.png`, `depth_overlay.png`, individual mask groups, and the merged visualization.
9. **Save Annotations** — `File → Save Annotations`.

> **Migration from v1.x**: the old one-shot `LiDAR Segment` is now two buttons. If you still want click-SAM as the primary segmenter (v1.x behavior), disable the generative backend or fall back to `git checkout v1.1.0`.

---

## Dataset Structure

ScatterLabel expects a **SemanticKITTI**-style directory layout:

```
SemanticKITTI_mini/
└── <sequence>/
    ├── calib.txt            # Camera & LiDAR calibration
    ├── image_0/             # Camera images (+ segment/ subdirectory)
    ├── image_2/
    ├── velodyne/            # LiDAR scans (.bin, XYZI format)
    └── scatter_label/       # Scatter annotation JSONs (auto-generated)
        └── <seq>_cam<idx>_<stem>.json
```

Output directories (auto-created):

```
SemanticKITTI_mini/
├── label_3D/    # Per-point semantic label arrays (.npy)
└── label_2D/    # Projected label visualizations (.png)
```

---

## Label Format

Scatter label JSON files store per-click annotations:

```json
[
  {"pos": [320, 240], "label": 1},
  {"pos": [512, 300], "label": 4}
]
```

3D label `.npy` files are integer arrays of shape `(N,)` where each value is a semantic class ID.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `No module named 'transformers.modeling_outputs'` | `pip install transformers==4.36.2` |
| `module 'torch' has no attribute 'frombuffer'` | Upgrade PyTorch to ≥ 1.10 (recommended 2.0.1) |
| `No module named 'pkg_resources'` | `pip install "setuptools<70"` |
| `Could not load Qt platform plugin "xcb"` | Replace `opencv-python` with `opencv-python-headless` |
| BERT download fails (network) | Download `bert-base-uncased` locally, set path in `GroundingDINO_SwinT_OGC.py` |
| NumPy 2.x crash with PyTorch | `pip install "numpy<2"` |

---

## Acknowledgements

- [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything) — Meta AI
- [GMFlow](https://github.com/haofeixu/gmflow) — Haofei Xu et al.
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) — IDEA Research
- [pydensecrf](https://github.com/lucasb-eyer/pydensecrf) — Lucas Beyer
- [SemanticKITTI](http://semantic-kitti.org/) — Dataset format reference

---

## License

This project is for research and internal use. Please refer to the licenses of the third-party components (SAM, GMFlow, Grounding DINO, pydensecrf) for redistribution terms.
