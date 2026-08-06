# scatterlabel/dialogs/settings_dialog.py
import os
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QListWidget, QStackedWidget,QMessageBox,
    QDialogButtonBox, QWidget, QFormLayout, QSpinBox, QCheckBox, QComboBox, QPushButton, QLabel, QFileDialog, QGridLayout, QGroupBox, QSlider)

from PyQt5.QtCore import Qt, pyqtSignal
class SettingsDialog(QDialog):
    alphaChanged = pyqtSignal(float)

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.config = config
        self.setGeometry(100, 100, 600, 400)

        # 建议：用垂直主布局，顶部放内容，底部放按钮
        root = QVBoxLayout()

        content_layout = QHBoxLayout()
        self.list_widget = QListWidget()
        self.list_widget.addItem("General")
        self.list_widget.addItem("Storage")
        self.list_widget.addItem("Experiment")
        self.list_widget.setCurrentRow(0)
        self.list_widget.currentRowChanged.connect(self.change_page)
        self.list_widget.setFixedWidth(150)
        self.list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.stack_widget = QStackedWidget()
        self.general_settings_widget = self.create_general_settings()
        self.storage_management_widget = self.create_storage_management()
        self.experiment_settings_widget = self.create_experiment_settings()
        self.stack_widget.addWidget(self.general_settings_widget)
        self.stack_widget.addWidget(self.storage_management_widget)
        self.stack_widget.addWidget(self.experiment_settings_widget)

        content_layout.addWidget(self.list_widget)
        content_layout.addWidget(self.stack_widget)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        root.addLayout(content_layout)
        root.addWidget(buttons)
        self.setLayout(root)

    def change_page(self, index):
        self.stack_widget.setCurrentIndex(index)
    def get_inputs(self):
        """
        收集 UI 参数 -> dict(默认)。如果 as_tuple=True, 则返回
        (optical_path, yaml_path, sam_checkpoint) 三元组以兼容旧代码。
        """
        # 小工具：清洗路径；过滤占位文本；展开 ~ 和环境变量
        def _clean_path(txt: str) -> str:
            if not isinstance(txt, str):
                return ""
            t = txt.strip()
            if t.lower() in {"no path selected", "no file selected", "no selected", "no file", "no path", ""}:
                return ""
            t = os.path.expanduser(os.path.expandvars(t))
            return t

        # 读取控件值（存在性做保护）
        
        sam_checkpoint     = _clean_path(getattr(self, "lbl_sam_ckpt", None).text() if hasattr(self, "lbl_sam_ckpt") else "")
        gmflow_checkpoint  = _clean_path(getattr(self, "lbl_gmflow_ckpt", None).text() if hasattr(self, "lbl_gmflow_ckpt") else "")
        calib              = _clean_path(getattr(self, "lbl_calib", None).text() if hasattr(self, "lbl_calib") else "")
        optical_path       = _clean_path(getattr(self, "lbl_optical_dir", None).text() if hasattr(self, "lbl_optical_dir") else "")
        labels_3D          = _clean_path(getattr(self, "lbl_labels3d_dir", None).text() if hasattr(self, "lbl_labels3d_dir") else "")
        label_2D           = _clean_path(getattr(self, "lbl_label2d_dir", None).text() if hasattr(self, "lbl_label2d_dir") else "")
        depth_fold         = _clean_path(getattr(self, "lbl_depth_dir", None).text() if hasattr(self, "lbl_depth_dir") else "")
        visible            = _clean_path(getattr(self, "lbl_visible_dir", None).text() if hasattr(self, "lbl_visible_dir") else "")

        gpu                = self.get_selected_gpus() if hasattr(self, "get_selected_gpus") else []
        iterations         = int(self.iterations_spin.value()) if hasattr(self, "iterations_spin") else 10
        propagate_n_frames = int(self.propagate_n_spin.value()) if hasattr(self, "propagate_n_spin") else 5
        labels_3D_vis      = bool(self.chk_labels3d_vis.isChecked()) if hasattr(self, "chk_labels3d_vis") else False
        model_type         = self.combo_model_type.currentText() if hasattr(self, "combo_model_type") else "vit_h"
        save_opt_flow      = bool(self.chk_save_opt_flow.isChecked()) if hasattr(self, "chk_save_opt_flow") else False
        save_depth         = bool(self.chk_save_depth.isChecked()) if hasattr(self, "chk_save_depth") else False
        save_visibility    = bool(self.chk_save_visibility.isChecked()) if hasattr(self, "chk_save_visibility") else False


        # 默认返回 dict：直接喂给 ParameterConfig.update(...)
        return {
            # 顶层路径/文件
            "sam_checkpoint": sam_checkpoint,
            "gmflow_checkpoint": gmflow_checkpoint,
            "calib": calib,

            # 目录参数
            "optical_path": optical_path,
            "labels_3D": labels_3D,
            "label_2D": label_2D,
            "depth_fold": depth_fold,
            "visible": visible,

            # 运行参数
            "gpu": gpu,
            "iterations": iterations,
            "labels_3D_vis": labels_3D_vis,
            "model_type": model_type,
            "save_opt_flow": save_opt_flow,
            "save_depth": save_depth,
            "save_visibility": save_visibility,
            "seg_overlay_alpha": float(self.slider_alpha.value()) / 100.0 if hasattr(self, "slider_alpha") else 0.5,
            "use_dwvf": bool(self.chk_use_dwvf.isChecked()) if hasattr(self, "chk_use_dwvf") else True,
            "export_depth_vis": bool(self.chk_export_depth_vis.isChecked()) if hasattr(self, "chk_export_depth_vis") else True,
        }
    def create_general_settings(self):
        w = QWidget()
        vbox = QVBoxLayout()
        form = QFormLayout()

        # ===== iterations（1-30）=====
        self.iterations_spin = QSpinBox()
        self.iterations_spin.setRange(1, 30)
        self.iterations_spin.setAccelerated(True)   # 按住可加速
        self.iterations_spin.setSingleStep(1)
        # 读取默认值（若无则给个合理默认，比如 10）
        default_iters = getattr(self.config, "iterations", 10)
        if not isinstance(default_iters, int) or not (1 <= default_iters <= 30):
            default_iters = 10
        self.iterations_spin.setValue(default_iters)
        self.iterations_spin.setToolTip("Iterations (1–30)")
        form.addRow("Iterations:", self.iterations_spin)

        # ===== SAM 2 传播帧数（1-10）=====
        self.propagate_n_spin = QSpinBox()
        self.propagate_n_spin.setRange(1, 10)
        self.propagate_n_spin.setSingleStep(1)
        default_n = getattr(self.config, "propagate_n_frames", 5)
        if not isinstance(default_n, int) or not (1 <= default_n <= 10):
            default_n = 5
        self.propagate_n_spin.setValue(default_n)
        self.propagate_n_spin.setToolTip("SAM 2 propagation: number of frames to propagate forward (1–10)")
        form.addRow("Propagate N Frames:", self.propagate_n_spin)

        # ===== Seg Overlay Alpha (0.00–1.00) =====
        try:
            default_alpha = float(getattr(self.config, "seg_overlay_alpha", 0.5))
        except Exception:
            default_alpha = 0.5
        default_alpha = max(0.0, min(1.0, default_alpha))
        alpha_row = QHBoxLayout()
        self.slider_alpha = QSlider(Qt.Horizontal)
        self.slider_alpha.setRange(0, 100)
        self.slider_alpha.setSingleStep(1)
        self.slider_alpha.setValue(int(round(default_alpha * 100)))
        self.slider_alpha.setToolTip("Segmentation overlay opacity (0.00–1.00)")
        self.lbl_alpha_value = QLabel(f"{default_alpha:.2f}")
        self.lbl_alpha_value.setFixedWidth(40)
        def _on_alpha_changed(v):
            a = v / 100.0
            self.lbl_alpha_value.setText(f"{a:.2f}")
            self.alphaChanged.emit(a)
        self.slider_alpha.valueChanged.connect(_on_alpha_changed)
        alpha_row.addWidget(self.slider_alpha)
        alpha_row.addWidget(self.lbl_alpha_value)
        form.addRow("Seg Overlay α:", alpha_row)

        # ===== labels_3D_vis（True/False）=====
        self.chk_labels3d_vis = QCheckBox("Enable 3D Labels Visualization")
        default_vis = bool(getattr(self.config, "labels_3D_vis", False))
        self.chk_labels3d_vis.setChecked(default_vis)
        form.addRow("Labels 3D Vis:", self.chk_labels3d_vis)        
        
        # ===== model_type（vit_h / vit_l / vit_b）=====
        self.combo_model_type = QComboBox()
        allowed_models = ["vit_h", "vit_l", "vit_b"]
        self.combo_model_type.addItems(allowed_models)
        default_model = getattr(self.config, "model_type", "vit_h")
        if default_model not in allowed_models:
            default_model = "vit_h"
        self.combo_model_type.setCurrentText(default_model)
        self.combo_model_type.setToolTip("SAM Model Type")
        form.addRow("Model Type:", self.combo_model_type)

        # ===== 三个布尔开关 =====
        self.chk_save_opt_flow = QCheckBox("Save Optical Flow outputs")
        self.chk_save_opt_flow.setChecked(bool(getattr(self.config, "save_opt_flow", False)))
        form.addRow("Save Opt Flow:", self.chk_save_opt_flow)

        self.chk_save_depth = QCheckBox("Save Depth outputs")
        self.chk_save_depth.setChecked(bool(getattr(self.config, "save_depth", False)))
        form.addRow("Save Depth:", self.chk_save_depth)

        self.chk_save_visibility = QCheckBox("Save Visibility outputs")
        self.chk_save_visibility.setChecked(bool(getattr(self.config, "save_visibility", False)))
        form.addRow("Save Visibility:", self.chk_save_visibility)        

        # ===== GPU 选择（0-7）=====
        gpu_group = QGroupBox("GPU Selection (0–7)")
        grid = QGridLayout()
        self.gpu_checkboxes = []

        # 创建 0-7 号卡的复选框，排成两行四列
        for i in range(8):
            cb = QCheckBox(str(i))
            self.gpu_checkboxes.append(cb)
            grid.addWidget(cb, i // 4, i % 4)

        # 底部功能按钮：全选 / 全不选 / 探测
        btn_row = QHBoxLayout()
        btn_all = QPushButton("Select All")
        btn_none = QPushButton("Select None")
        btn_detect = QPushButton("Detect GPUs")  # 可选：用 torch 探测数量

        btn_row.addWidget(btn_all)
        btn_row.addWidget(btn_none)
        btn_row.addWidget(btn_detect)

        # 绑定事件
        btn_all.clicked.connect(lambda: [cb.setChecked(True) for cb in self.gpu_checkboxes])
        btn_none.clicked.connect(lambda: [cb.setChecked(False) for cb in self.gpu_checkboxes])
        btn_detect.clicked.connect(self._auto_select_detected_gpus)

        gpu_group.setLayout(grid)
        vbox.addLayout(form)
        vbox.addWidget(gpu_group)
        vbox.addLayout(btn_row)

        # 根据默认参数初始化勾选
        self._init_default_gpus()

        w.setLayout(vbox)
        return w

    def create_storage_management(self):
        w = QWidget()
        lay = QVBoxLayout()
        form = QFormLayout()

        # --- Optical Flow 路径（建议：选择目录。如果你需要选择文件，见下方注释） ---
        optical_v = QVBoxLayout()
        self.btn_optical_dir = QPushButton("Select Folder", self)  # 如果选文件就写 "Select File"
        self.btn_optical_dir.setFixedWidth(150)
        self.btn_optical_dir.clicked.connect(self.select_optical_dir)
        self.lbl_optical_dir = QLabel(self)
        optical_v.addWidget(self.btn_optical_dir)
        optical_v.addWidget(self.lbl_optical_dir)
        form.addRow("Optical Flow:", optical_v)

        # ---- labels_3D 目录 ----
        l3d_v = QVBoxLayout()
        self.btn_labels3d_dir = QPushButton("Select Folder", self)
        self.btn_labels3d_dir.setFixedWidth(150)
        self.btn_labels3d_dir.setToolTip("Select 3D labels folder")
        self.btn_labels3d_dir.clicked.connect(self.select_labels3d_dir)
        self.lbl_labels3d_dir = QLabel(self)
        l3d_v.addWidget(self.btn_labels3d_dir)
        l3d_v.addWidget(self.lbl_labels3d_dir)
        form.addRow("Labels 3D:", l3d_v)

        # ---- label_2D 目录 ----
        l2d_v = QVBoxLayout()
        self.btn_label2d_dir = QPushButton("Select Folder", self)
        self.btn_label2d_dir.setFixedWidth(150)
        self.btn_label2d_dir.setToolTip("Select 2D labels folder")
        self.btn_label2d_dir.clicked.connect(self.select_label2d_dir)
        self.lbl_label2d_dir = QLabel(self)
        l2d_v.addWidget(self.btn_label2d_dir)
        l2d_v.addWidget(self.lbl_label2d_dir)
        form.addRow("Labels 2D:", l2d_v)
        
        # ---- Scatter label 目录 ----
        scatter_v = QVBoxLayout()
        self.btn_scatter_dir = QPushButton("Select Folder", self)
        self.btn_scatter_dir.setFixedWidth(150)
        self.btn_scatter_dir.setToolTip("Select scatter labels folder")
        self.btn_scatter_dir.clicked.connect(self.select_scatter_dir)
        self.lbl_scatter_dir = QLabel(self)
        scatter_v.addWidget(self.btn_scatter_dir)
        scatter_v.addWidget(self.lbl_scatter_dir)
        form.addRow("Scatter Labels:", scatter_v)
        
        

        # ---- visible 目录 (生成式 mask 中间产物) ----
        vis_v = QVBoxLayout()
        self.btn_visible_dir = QPushButton("Select Folder", self)
        self.btn_visible_dir.setFixedWidth(150)
        self.btn_visible_dir.setToolTip("Select visible (generative outputs) folder")
        self.btn_visible_dir.clicked.connect(self.select_visible_dir)
        self.lbl_visible_dir = QLabel(self)
        vis_v.addWidget(self.btn_visible_dir)
        vis_v.addWidget(self.lbl_visible_dir)
        form.addRow("Visible Dir:", vis_v)

        # ---- depth_fold 目录 ----
        depth_v = QVBoxLayout()
        self.btn_depth_dir = QPushButton("Select Folder", self)
        self.btn_depth_dir.setFixedWidth(150)
        self.btn_depth_dir.setToolTip("Select depth folder")
        self.btn_depth_dir.clicked.connect(self.select_depth_dir)
        self.lbl_depth_dir = QLabel(self)
        depth_v.addWidget(self.btn_depth_dir)
        depth_v.addWidget(self.lbl_depth_dir)
        form.addRow("Depth Folder:", depth_v)

        # ---- sam_checkpoint 文件 ----
        sam_v = QVBoxLayout()
        self.btn_sam_ckpt = QPushButton("Select File", self)
        self.btn_sam_ckpt.setFixedWidth(150)
        self.btn_sam_ckpt.setToolTip("Select SAM checkpoint file (*.pth, *.pt, *.ckpt)")
        self.btn_sam_ckpt.clicked.connect(self.select_sam_ckpt_file)
        self.lbl_sam_ckpt = QLabel(self)
        sam_v.addWidget(self.btn_sam_ckpt)
        sam_v.addWidget(self.lbl_sam_ckpt)
        form.addRow("SAM Checkpoint:", sam_v)

        # ---- gmflow_checkpoint 文件 ----
        gm_v = QVBoxLayout()
        self.btn_gmflow_ckpt = QPushButton("Select File", self)
        self.btn_gmflow_ckpt.setFixedWidth(150)
        self.btn_gmflow_ckpt.setToolTip("Select GMFlow checkpoint file (*.pth, *.pt, *.ckpt)")
        self.btn_gmflow_ckpt.clicked.connect(self.select_gmflow_ckpt_file)
        self.lbl_gmflow_ckpt = QLabel(self)
        gm_v.addWidget(self.btn_gmflow_ckpt)
        gm_v.addWidget(self.lbl_gmflow_ckpt)
        form.addRow("GMFlow Checkpoint:", gm_v)
        
        # ---- calib.txt 文件 ----
        calib_v = QVBoxLayout()
        self.btn_calib = QPushButton("Select File", self)
        self.btn_calib.setFixedWidth(150)
        self.btn_calib.setToolTip("Select calibration file (*.txt)")
        self.btn_calib.clicked.connect(self.select_calib_file)
        self.lbl_calib = QLabel(self)
        calib_v.addWidget(self.btn_calib)
        calib_v.addWidget(self.lbl_calib)
        form.addRow("Calibration File:", calib_v)

        

        lay.addLayout(form)
        w.setLayout(lay)

        # 初始化显示默认路径
        self._init_default_paths()
        return w

    def _set_label_or_placeholder(self, label: QLabel, path: str):
        label.setText(path if path else "No path selected")

    def _existing_dir_or_empty(self, path: str):
        return path if (path and os.path.isdir(path)) else ""

    def _existing_file_or_dir(self, path: str):
        # 用于 getOpenFileName 的初始目录 —— 允许传文件或目录
        if path and os.path.exists(path):
            return path if os.path.isdir(path) else os.path.dirname(path)
        return ""
    def _init_default_paths(self):
        # Optical Flow
        self._set_label_or_placeholder(self.lbl_optical_dir, getattr(self.config, "optical_path", ""))

        # Labels 3D 目录
        self._set_label_or_placeholder(self.lbl_labels3d_dir, getattr(self.config, "labels_3D", ""))
        
        # Scatter labels 目录
        self._set_label_or_placeholder(self.lbl_scatter_dir, getattr(self.config, "scatter_label", ""))

        # Labels 2D 目录
        self._set_label_or_placeholder(self.lbl_label2d_dir, getattr(self.config, "label_2D", ""))

        # Depth 目录
        self._set_label_or_placeholder(self.lbl_depth_dir, getattr(self.config, "depth_fold", ""))

        # Visible 目录
        self._set_label_or_placeholder(self.lbl_visible_dir, getattr(self.config, "visible", ""))

        # SAM ckpt 文件
        self._set_label_or_placeholder(self.lbl_sam_ckpt, getattr(self.config, "sam_checkpoint", ""))

        # GMFlow ckpt 文件
        self._set_label_or_placeholder(self.lbl_gmflow_ckpt, getattr(self.config, "gmflow_checkpoint", ""))
        
        # calib 文件
        self._set_label_or_placeholder(self.lbl_calib, getattr(self.config, "calib", ""))

    def select_optical_dir(self):
        start_dir = self._existing_dir_or_empty(getattr(self.config, "optical_path", ""))
        path = self._select_dir_allow_create("Select Optical Flow Folder", start_dir)
        if path:
            self.config.optical_path = path
            self.lbl_optical_dir.setText(path)
    def select_labels3d_dir(self):
        start_dir = self._existing_dir_or_empty(getattr(self.config, "labels_3D", ""))
        path = self._select_dir_allow_create("Select Labels 3D Folder", start_dir)
        if path:
            self.config.labels_3D = path
            self.lbl_labels3d_dir.setText(path)

    def select_label2d_dir(self):
        start_dir = self._existing_dir_or_empty(getattr(self.config, "label_2D", ""))
        path = self._select_dir_allow_create("Select Labels 2D Folder", start_dir)
        if path:
            self.config.label_2D = path
            self.lbl_label2d_dir.setText(path)

    def select_scatter_dir(self):
        start_dir = self._existing_dir_or_empty(getattr(self.config, "scatter_label", ""))
        path = self._select_dir_allow_create("Select Scatter Labels Folder", start_dir)
        if path:
            self.config.scatter_label = path
            self.lbl_scatter_dir.setText(path)

    def select_visible_dir(self):
        start_dir = self._existing_dir_or_empty(getattr(self.config, "visible", ""))
        path = self._select_dir_allow_create("Select Visible Folder", start_dir)
        if path:
            self.config.visible = path
            self.lbl_visible_dir.setText(path)

    def select_depth_dir(self):
        start_dir = self._existing_dir_or_empty(getattr(self.config, "depth_fold", ""))
        path = self._select_dir_allow_create("Select Depth Folder", start_dir)
        if path:
            self.config.depth_fold = path
            self.lbl_depth_dir.setText(path)

    def select_sam_ckpt_file(self):
        start_dir = self._existing_file_or_dir(getattr(self.config, "sam_checkpoint", ""))
        path, _ = QFileDialog.getOpenFileName(
            self, "Select SAM Checkpoint",
            start_dir,
            "Checkpoints (*.pth *.pt *.ckpt);;All Files (*)"
        )
        if path:
            self.config.sam_checkpoint = path
            self.lbl_sam_ckpt.setText(path)

    def select_gmflow_ckpt_file(self):
        start_dir = self._existing_file_or_dir(getattr(self.config, "gmflow_checkpoint", ""))
        path, _ = QFileDialog.getOpenFileName(
            self, "Select GMFlow Checkpoint",
            start_dir,
            "Checkpoints (*.pth *.pt *.ckpt);;All Files (*)"
        )
        if path:
            self.config.gmflow_checkpoint = path
            self.lbl_gmflow_ckpt.setText(path)
            
            
    def select_calib_file(self):
        start_dir = self._existing_file_or_dir(getattr(self.config, "calib", ""))
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Calibration File",
            start_dir,
            "Text Files (*.txt);;All Files (*)"
        )
        if path:
            self.config.calib = path
            self.lbl_calib.setText(path)


    def _init_default_gpus(self):
        """根据 self.config.gpu 初始化勾选状态。允许 list/tuple/逗号分隔字符串。"""
        default = getattr(self.config, "gpu", [])
        # 兼容字符串，比如 "0,1"
        if isinstance(default, str):
            try:
                default = [int(x.strip()) for x in default.split(",") if x.strip() != ""]
            except Exception:
                default = []
        if not isinstance(default, (list, tuple)):
            default = []
        valid = set(i for i in default if isinstance(i, int) and 0 <= i < 8)
        for i, cb in enumerate(self.gpu_checkboxes):
            cb.setChecked(i in valid)

    def _auto_select_detected_gpus(self):
        """尝试用 torch 探测可用 GPU，并勾选 [0..count-1]。失败则不动。"""
        try:
            import torch
            if torch.cuda.is_available():
                count = torch.cuda.device_count()
            else:
                count = 0
        except Exception:
            count = 0
        for i, cb in enumerate(self.gpu_checkboxes):
            cb.setChecked(i < count)

    def get_selected_gpus(self):
        """返回勾选的 GPU 列表，如 [0,1]."""
        return [i for i, cb in enumerate(self.gpu_checkboxes) if cb.isChecked()]




    def _select_dir_allow_create(self, title: str, start_dir: str) -> str:
        """
        单个对话框完成：选择已存在目录，或在输入框里键入新目录名后直接“确定”，
        若不存在则自动创建后返回。
        """
        from PyQt5.QtWidgets import QFileDialog, QDialog, QMessageBox

        dlg = QFileDialog(self, title)
        dlg.setOption(QFileDialog.DontUseNativeDialog, True)  # 非原生，有可编辑输入框
        dlg.setFileMode(QFileDialog.AnyFile)                  # 允许输入“任意路径”
        dlg.setAcceptMode(QFileDialog.AcceptSave)             # 像“保存”一样允许不存在
        dlg.setNameFilter("Folders (*)")                      # 视觉提示
        if start_dir:
            dlg.setDirectory(start_dir)

        if dlg.exec_() == QDialog.Accepted:
            path = os.path.normpath(dlg.selectedFiles()[0].strip())
            if not path:
                return ""
            # 如果用户选中了一个已存在的文件，把它的目录当作结果
            if os.path.isfile(path):
                path = os.path.dirname(path)
            # 不存在就创建
            if not os.path.exists(path):
                try:
                    os.makedirs(path, exist_ok=True)
                except Exception as e:
                    QMessageBox.critical(self, "Create Folder Failed",
                                        f"Failed to create folder:\n{path}\n\n{e}")
                    return ""
            return path
        return ""


    def accept(self):
        # 运行参数
        self.config.gpu = self.get_selected_gpus()
        self.config.iterations = int(self.iterations_spin.value())
        self.config.propagate_n_frames = int(self.propagate_n_spin.value()) if hasattr(self, "propagate_n_spin") else 5
        self.config.labels_3D_vis = bool(self.chk_labels3d_vis.isChecked())
        self.config.model_type = self.combo_model_type.currentText()
        self.config.save_opt_flow = bool(self.chk_save_opt_flow.isChecked())
        self.config.save_depth = bool(self.chk_save_depth.isChecked())
        self.config.save_visibility = bool(self.chk_save_visibility.isChecked())
        try:
            self.config.seg_overlay_alpha = float(self.slider_alpha.value()) / 100.0
        except Exception:
            pass

        # 目录类字段：写回前先确保存在
        def _ensure_dir(path_str):
            path = path_str.strip()
            if path and not os.path.exists(path):
                os.makedirs(path, exist_ok=True)
            return path

        self.config.optical_path  = _ensure_dir(self.lbl_optical_dir.text())
        self.config.labels_3D     = _ensure_dir(self.lbl_labels3d_dir.text())
        self.config.label_2D      = _ensure_dir(self.lbl_label2d_dir.text())
        self.config.depth_fold    = _ensure_dir(self.lbl_depth_dir.text())
        self.config.scatter_label = _ensure_dir(self.lbl_scatter_dir.text())
        self.config.visible       = _ensure_dir(self.lbl_visible_dir.text())

        # 文件类字段：仅当真实存在时才更新
        sam_ckpt = self.lbl_sam_ckpt.text().strip()
        if os.path.isfile(sam_ckpt):
            self.config.sam_checkpoint = sam_ckpt

        gmflow_ckpt = self.lbl_gmflow_ckpt.text().strip()
        if os.path.isfile(gmflow_ckpt):
            self.config.gmflow_checkpoint = gmflow_ckpt

        calib_file = self.lbl_calib.text().strip()
        if os.path.isfile(calib_file):
            self.config.calib = calib_file

        super().accept()
    def create_experiment_settings(self):
        """Experiment 页：实验性功能开关。"""
        w = QWidget()
        vbox = QVBoxLayout()
        form = QFormLayout()

        self.chk_use_dwvf = QCheckBox("Use DWVF (Depth-Weighted Visibility Fusion)")
        default_dwvf = bool(getattr(self.config, "use_dwvf", True))
        self.chk_use_dwvf.setChecked(default_dwvf)
        self.chk_use_dwvf.setToolTip(
            "勾选：使用深度加权可见性融合（DWVF，默认）\n"
            "取消：使用全图优先级覆盖（大 cid 覆盖小 cid，对比基线）"
        )
        form.addRow("Mask Fusion:", self.chk_use_dwvf)

        self.chk_export_depth_vis = QCheckBox("Export depth rainbow PNG + overlay to Visible/")
        default_export = bool(getattr(self.config, "export_depth_vis", True))
        self.chk_export_depth_vis.setChecked(default_export)
        self.chk_export_depth_vis.setToolTip(
            "勾选（默认）：2D Segment 时把 DWVF 用的深度图渲染成彩虹图\n"
            "    → <Visible>/<seq>/<cam>/<stem>/depth_rainbow.png\n"
            "    → <Visible>/<seq>/<cam>/<stem>/depth_overlay.png（叠加到原图）\n"
            "取消：不写调试深度图"
        )
        form.addRow("Depth Debug:", self.chk_export_depth_vis)

        vbox.addLayout(form)
        vbox.addStretch()
        w.setLayout(vbox)
        return w
