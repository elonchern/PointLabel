# PointLabel

**PointLabel** is a semi-automatic 3D point cloud semantic annotation tool built with PyQt5. It combines click-based image segmentation (SAM), optical flow propagation (GMFlow), open-vocabulary detection (Grounding DINO), and 2D-to-3D label lifting to streamline LiDAR semantic annotation for autonomous driving datasets.

---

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

- **Click-based Instance Labeling** — Click on objects in camera images to assign semantic labels interactively.
- **SAM-powered Segmentation** — Segment Anything Model (ViT-B) generates high-quality 2D instance masks from user clicks.
- **Grounding DINO Auto-Annotation** — Open-vocabulary object detection automatically generates scatter-point annotations from class names, reducing manual clicks.
- **2D → 3D Label Lifting** — Projects 2D segmentation masks onto LiDAR point clouds using calibration matrices.
- **NAMF Label Fusion** — Neighborhood-Assisted Majority Fusion resolves multi-camera label conflicts with spatial KD-Tree voting.
- **CRF Refinement** — Dense CRF post-processing improves label boundary quality using depth and visibility cues.
- **Optical Flow Propagation** — GMFlow propagates scatter-point annotations across consecutive frames automatically.
- **Multi-Camera Support** — Handles `image_0` ~ `image_5` with per-camera calibration (`Pk`, `Trk`).
- **SemanticKITTI Compatible** — Designed around the SemanticKITTI dataset structure (velodyne `.bin`, `calib.txt`, label `.npy`).
- **PLY Visualization Export** — Exports labeled point clouds as colored `.ply` files for 3D review.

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
│   ├── auto_annotator.py   # Grounding DINO auto scatter-point annotation
│   ├── image_seg.py        # SAMWrapper — SAM inference & mask saving
│   ├── semantic.py         # SemanticPipeline — 2D→3D full pipeline
│   ├── optical_flow.py     # GMFlow inference & scatter-point propagation
│   ├── label_fuser.py      # NAMFLabelFuser — multi-camera label fusion
│   ├── def_function.py     # Helper functions
│   └── dataset_index.py    # DatasetIndex — SQLite annotation path registry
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
│   ├── widgets.py          # PointCloudWidget, ToolTip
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

## Data Flow

```
User clicks on image object
        │
        ▼
SAMWrapper.segment_to_file()
  → SAM generates 2D instance mask
  → Mask saved to image_X/segment/
        │
        ▼
Scatter label JSON saved
  (DatasetIndex → <seq>_cam<idx>_<stem>.json)
        │
        ▼
[Optional] Grounding DINO Auto-Annotation
  → Open-vocabulary detection generates scatter points from class names
        │
        ▼
[Optional] GMFlow Optical Flow
  → Propagates scatter points to adjacent frames
        │
        ▼
SemanticPipeline.run_2d3d()
  1. Load velodyne .bin point cloud
  2. read_calib() → P_map, Tr_map
  3. select_points_in_frustum() → visible points
  4. PointCloudProjector → depth map & visibility
  5. map_pointcloud_to_image() → pixel-point correspondence
  6. Sample label from scatter JSON masks
  7. NAMFLabelFuser → resolve multi-camera conflicts
  8. CRFRefiner → boundary refinement
        │
        ▼
Output
  → label_3D/<stem>.npy   (per-point semantic labels)
  → label_2D/<stem>.png   (projected label visualization)
  → <stem>.ply            (colored point cloud for 3D review)
```

---

## Requirements

### Environment

- Python 3.10
- CUDA 11.8
- conda environment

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
```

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
cd /path/to/ScatterLabel
python -m ScatterLabel.app
```

### Annotation Workflow

1. **Open Directory** — Click the folder icon or use `File → Open Dir` to load a dataset sequence.
2. **Select Image** — Browse image files in the left file panel.
3. **Click to Label** — Select a semantic label from the label panel, then click on objects in the image view.
4. **Auto Annotate** — Use Grounding DINO to automatically generate scatter points from class names.
5. **Image Segment** (`Tools → Image Segment`) — Run SAM segmentation on the current image.
6. **Propagate with Optical Flow** (`Tools → Optical Flow`) — Propagate scatter labels to neighboring frames using GMFlow.
7. **LiDAR Segment** (`Tools → LiDAR Segment`) — Run the full 2D→3D pipeline to generate semantic labels on the point cloud.
8. **Repair Mask** (`Tools → Repair Mask`) — Open the floating repair toolbar to fix 2D segmentation errors with Lasso/Rect + Clear/Assign/SAM, then *Commit* (auto `.bak` backup) or *Rollback*.
9. **Save / Load Annotations** — Use `File → Save Annotations` / `Load Annotations`.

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
