# PointLabel — AI Agent Instructions

PointLabel is a semi-automatic 3D point cloud semantic annotation tool built with **PyQt5 + Python 3.10**. It uses SAM 2 (video propagation + click repair) and a generative image-editing backend to project 2D masks onto LiDAR point clouds for SemanticKITTI-style datasets.

## Environment Setup

```bash
conda create -n ScatterLabel python=3.10 -y && conda activate ScatterLabel

# PyTorch (CUDA 11.8 required)
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 torchaudio==2.0.2+cu118 \
    --extra-index-url https://download.pytorch.org/whl/cu118

pip install "setuptools<70"           # MUST come before GroundingDINO build
pip install -r requirements.txt
pip install git+https://github.com/lucasb-eyer/pydensecrf.git
cd GroundingDINO && pip install -e . --no-build-isolation && cd ..
```

> **China mainland**: use `HF_ENDPOINT=https://hf-mirror.com` or download wheels offline. See [README.md](README.md) for details.

## Run

```bash
cd /home/admin625/Project
python -m PointLabel.app          # uses config/path_config.yaml by default
```

Edit `config/path_config.yaml` to point dataset and checkpoint paths before first run.

## Architecture

See [README.md](README.md) for the full directory tree and data flow diagram.

| Package | Responsibility |
|---------|---------------|
| `app.py` | Entry point — config loading & `QApplication` init |
| `main_window.py` | `PointLabel(QMainWindow)` — all UI interaction |
| `core/` | `ParameterConfig` / `LabelConfig` (YAML loaders), calibration & frustum geometry |
| `services/` | Pipeline services: SAM inference, GMFlow propagation, Grounding DINO auto-annotation, 2D→3D semantic pipeline, NAMF label fusion, SQLite annotation index |
| `CRF/` | `CRFRefiner` (pydensecrf wrapper), depth map utilities, 3D→2D projector |
| `external/` | Thin adapters for SAM & GMFlow model loading; vendored source under `gmflow/` and `segment_anything/` |
| `ui/` | `PointCloudWidget`, `_ImageView` (QGraphicsView image panel), `FlowLayout`, Qt stylesheets |
| `visualization/` | `point2cam_label`, `labeled_point2ply` (.ply export) |
| `dialogs/` | `LabelDialog`, `SettingsDialog` |
| `io/` | File I/O helpers |
| `config/` | `path_config.yaml` (runtime paths/params), `scatter_label.yaml` (label id/name/color) |
| `checkpoint/` | Model weights (not committed to git) |

## Key Conventions

- **All imports are relative** — the package root is `PointLabel/`. Use `from .module import X`.
- **Background work uses `QThread`** — see `SemanticWorker` in `main_window.py` as the pattern. Emit `finished` / `error` signals; never call Qt UI methods from a worker thread.
- **Image display uses `_ImageView(QGraphicsView)`** (`ui/widgets.py`). Zoom via `view.setTransform()`, drag via `setDragMode()`, annotation dots as `QGraphicsEllipseItem`. Click coordinates: `view.viewport().installEventFilter(self)` + `view.mapToScene(event.pos())`.
- **OpenCV**: always use `opencv-python-headless`. Do **not** add `opencv-python` — it conflicts with PyQt5's Qt plugin loader.
- **Label definitions** live in `config/scatter_label.yaml` (id, name, RGB color). Load them with `LabelConfig.load_yaml_file()`.
- **Annotation paths** are tracked in an SQLite database via `services/dataset_index.py` (`DatasetIndex`). Do not hard-code scatter-label JSON paths.
- **Dataset format**: SemanticKITTI — velodyne `.bin`, `calib.txt`, labels as `.npy`. Multi-camera images are named `image_0` … `image_5`.
- **Checkpoint paths** are resolved relative to the package directory via `app._resolve_path()` so the app works regardless of `cwd`.

## Common Pitfalls

- `pydensecrf` has no PyPI wheel for Python 3.10 — it must be built from source (see README).
- GMFlow config fields `attn_splits_list`, `corr_radius_list`, `prop_radius_list` in `path_config.yaml` are YAML sequences (lists), not scalars.
- **eventFilter on `_ImageView`** must be installed on `imageView.viewport()`, not on `imageView` itself — `QGraphicsView` delivers mouse events to its internal viewport child.
- `sam2/` is a git submodule — run `git submodule update --init` after cloning.
