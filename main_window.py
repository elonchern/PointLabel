# -*- coding: utf-8 -*-
import os, sys, json
import numpy as np
from pathlib import Path
import re
from plyfile import PlyData
from PyQt5.QtWidgets import (
    QMainWindow, QAction, QFileDialog, QVBoxLayout, QWidget, QSplitter,
    QPushButton, QListWidget, QHBoxLayout, QLabel, QScrollArea, QDockWidget,
    QSlider, QProgressBar, QMessageBox, QListWidgetItem, QDialog, QStackedWidget,
    QRadioButton, QButtonGroup, QSizePolicy, QApplication, QInputDialog
)
from PyQt5.QtCore import Qt, QPoint, QSize, QEvent, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QPixmap, QColor, QPainter, QPen, QIcon, QFont

# ==== 相对导入：来自我们拆分后的模块 ====
from .ui.layouts import FlowLayout
from .ui.widgets import PointCloudWidget, ImageSegWidget, ToolTip
from .dialogs.label_dialog import LabelDialog
from .dialogs.settings_dialog import SettingsDialog
from .core.config import LabelConfig, ParameterConfig
from .core.geometry import read_calib, select_points_in_frustum
from .services.image_seg import SAMWrapper
# from .services.optical_flow import run_optical_flow
from .services.semantic import SemanticPipeline
from .services.dataset_index import DatasetIndex
from .visualization.visualize import point2cam_label, labeled_point2ply
from .utlis.check_dir import ensure_dir_exists

class _2DWorker(QThread):
    """后台线程执行 2D 生成式分割，写出 seg2d_raw / 可视化 PNG / gen_dir。"""
    finished = pyqtSignal(dict)   # {"img_vis": str, "seg2d_raw": str, "gen_dir": str}
    error    = pyqtSignal(str)

    def __init__(self, pipeline, image_path, ann_index, save_dir_2d):
        super().__init__()
        self.pipeline    = pipeline
        self.image_path  = image_path
        self.ann_index   = ann_index
        self.save_dir_2d = save_dir_2d

    def run(self):
        try:
            result = self.pipeline.run_2d(
                self.image_path,
                ann_index=self.ann_index,
                save_dir_2d=self.save_dir_2d,
            )
            self.finished.emit(result or {})
        except Exception as e:
            self.error.emit(str(e))


class _3DWorker(QThread):
    """后台线程执行 3D 投影/CRF/NAMF 融合，写出 seg3d / ply。"""
    finished = pyqtSignal(dict)   # {"ply_path": str|None, "seg3d_path": str}
    error    = pyqtSignal(str)

    def __init__(self, pipeline, image_path, ann_index):
        super().__init__()
        self.pipeline   = pipeline
        self.image_path = image_path
        self.ann_index  = ann_index

    def run(self):
        try:
            result = self.pipeline.run_3d(
                self.image_path,
                ann_index=self.ann_index,
            )
            self.finished.emit(result or {})
        except Exception as e:
            self.error.emit(str(e))


class _TemporalWorker(QThread):
    """后台线程：SAM 2 时序传播，写出 seg2d_raw 并注册到 DatasetIndex。"""
    progress = pyqtSignal(int, int, str)   # (done, total, frame_path)
    finished = pyqtSignal(dict)            # {frame_path: npy_path, ...}
    error    = pyqtSignal(str)

    def __init__(self, propagator, source_image_path, frame_paths, ann_index, save_dir):
        super().__init__()
        self.propagator        = propagator
        self.source_image_path = source_image_path
        self.frame_paths       = frame_paths
        self.ann_index         = ann_index
        self.save_dir          = save_dir

    def run(self):
        try:
            results = self.propagator.propagate(
                self.source_image_path,
                self.frame_paths,
                self.ann_index,
                self.save_dir,
                progress_callback=lambda done, total, fp: self.progress.emit(done, total, fp),
            )
            self.finished.emit(results or {})
        except Exception as e:
            self.error.emit(str(e))



class _Multi2DWorker(QThread):
    """后台线程：循环执行 (run_2d → SAM2传播) 直到序列末尾。"""
    progress  = pyqtSignal(int, int, str)   # done, total, message
    finished  = pyqtSignal(list)            # processed frame paths
    error     = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, config, current_frame, ann_index, save_dir_2d, n_frames):
        super().__init__()
        self.config        = config
        self.current_frame = current_frame
        self.ann_index     = ann_index
        self.save_dir_2d   = save_dir_2d
        self.n_frames      = n_frames
        self._cancel       = False

    def request_cancel(self):
        self._cancel = True

    def run(self):
        try:
            from .services.temporal_propagator import TemporalPropagator
            all_frames = [self.current_frame] + self.ann_index.list_all_frames_after(self.current_frame)
            total      = len(all_frames)
            pipeline   = SemanticPipeline(self.config)
            propagator = TemporalPropagator(self.config)
            processed  = []
            i = 0
            while i < total and not self._cancel:
                anchor = all_frames[i]
                fname  = os.path.basename(anchor)
                self.progress.emit(i, total, f"2D Seg: {fname}")
                pipeline.run_2d(anchor, ann_index=self.ann_index, save_dir_2d=self.save_dir_2d)
                processed.append(anchor)
                self.progress.emit(i + 1, total, f"2D done: {fname}")
                batch = all_frames[i + 1: i + 1 + self.n_frames]
                if batch and not self._cancel:
                    # _base: index of first batch frame in all_frames — used to
                    # map SAM2's local frame_idx back to overall progress safely.
                    _base = i + 1
                    _bn   = len(batch)
                    propagator.propagate(
                        anchor, batch, self.ann_index, self.save_dir_2d,
                        progress_callback=lambda d, _t, fp, base=_base, bn=_bn: self.progress.emit(
                            min(base + d, total), total,
                            f"SAM2 {min(d, bn)}/{bn}: {os.path.basename(fp)}"
                        ),
                    )
                    processed.extend(batch)
                i += self.n_frames + 1
            if self._cancel:
                self.cancelled.emit()
            else:
                self.progress.emit(total, total, "Done")
                self.finished.emit(processed)
        except Exception as e:
            self.error.emit(str(e))


class _Multi3DWorker(QThread):
    """后台线程：对所有有 seg2d_raw 的帧批量执行 run_3d。"""
    progress  = pyqtSignal(int, int, str)
    finished  = pyqtSignal(list)
    error     = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, config, current_frame, ann_index):
        super().__init__()
        self.config        = config
        self.current_frame = current_frame
        self.ann_index     = ann_index
        self._cancel       = False

    def request_cancel(self):
        self._cancel = True

    def run(self):
        try:
            frames    = [self.current_frame] + self.ann_index.list_frames_with_seg2d_raw_after(self.current_frame)
            total     = len(frames)
            pipeline  = SemanticPipeline(self.config)
            processed = []
            for i, frame in enumerate(frames):
                if self._cancel:
                    break
                fname = os.path.basename(frame)
                self.progress.emit(i, total, f"3D Seg: {fname}")
                pipeline.run_3d(frame, ann_index=self.ann_index)
                processed.append(frame)
                self.progress.emit(i + 1, total, f"3D done: {fname}")
            if self._cancel:
                self.cancelled.emit()
            else:
                self.progress.emit(total, total, "Done")
                self.finished.emit(processed)
        except Exception as e:
            self.error.emit(str(e))


class _MultiProgressDialog(QDialog):
    """多帧处理进度对话框，连接 _Multi*Worker 的信号。"""

    def __init__(self, worker, title, parent=None):
        super().__init__(parent)
        self._worker  = worker
        self._result  = []
        self._errored = False
        self.setWindowTitle(title)
        self.setMinimumWidth(440)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)

        layout = QVBoxLayout(self)
        self._label = QLabel("Initializing…")
        self._label.setWordWrap(True)
        self._bar   = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self._on_cancel)
        layout.addWidget(self._label)
        layout.addWidget(self._bar)
        layout.addWidget(self._cancel_btn)

        worker.progress.connect(self._on_progress)
        worker.finished.connect(self._on_worker_finished)
        worker.error.connect(self._on_worker_error)
        worker.cancelled.connect(self._on_worker_cancelled)

    def _on_cancel(self):
        self._worker.request_cancel()
        self._cancel_btn.setEnabled(False)
        self._label.setText("Cancelling… (waiting for current operation to finish)")

    def _on_progress(self, done, total, msg):
        pct = int(done * 100 / total) if total > 0 else 0
        self._bar.setValue(pct)
        self._label.setText(f"[{done}/{total}] {msg}")
        p = self.parent()
        if p and hasattr(p, 'statusBar'):
            p.statusBar().showMessage(f"[{done}/{total}] {msg}")

    def _on_worker_finished(self, processed):
        self._result = processed
        self._bar.setValue(100)
        self.accept()

    def _on_worker_error(self, msg):
        self._errored = True
        self.reject()
        QMessageBox.critical(self.parent(), "Error", msg)

    def _on_worker_cancelled(self):
        self.reject()

    def get_result(self):
        return self._result


class PointLabel(QMainWindow):
    def __init__(self, config: ParameterConfig):
        super().__init__()
        
        self.config = config
        self.labels = {}
        self.active_label = None
        self.pcd_window = None
        self.click_data = []
        self.segmenter = None
        self.folderPath = None
        self.current_file = None
        self.scale_factor = 1.0  # 初始缩放比例
        self.drag_mode = False
        self._drag_pos = None
        self._zoom_smooth_timer = QTimer(self)
        self._zoom_smooth_timer.setSingleShot(True)
        self._zoom_smooth_timer.setInterval(200)
        
        self.initUI()
        self._zoom_smooth_timer.timeout.connect(self._zoom_apply_smooth)
        self.setMouseTracking(True)
        self.image_label.setMouseTracking(True)
        self.imageFrame.setMouseTracking(True)
    def initUI(self):

        self.ann_index = DatasetIndex(dataset_root_name="SemanticKITTI_mini", labels_root=self.config.scatter_label)

        # QSS 路径调整
        qss_path = os.path.join(os.path.dirname(__file__), 'ui', 'qss', 'demo.qss')
        if os.path.exists(qss_path):
            with open(qss_path, encoding='utf-8') as f:
                self.setStyleSheet(f.read())

        # 图标路径建议集中放 resource/icon/
        icon_dir = os.path.join(os.path.dirname(__file__), 'resource', 'icon')
        # 例如：
        # self.btnOpenFolder.setIcon(QIcon(os.path.join(icon_dir, 'Dir.png')))

        # ... 其余 UI 构建代码基本保持不变 ...
        
        self.setWindowTitle("PointLabel")
        self.setGeometry(100, 100, 1200, 800)
        self.statusBar().setStyleSheet(
            "QStatusBar { background: #D6EAF8; border: 1px solid black; color: black; }"
        )
        self._toolTip = ToolTip(parent=self)
        # self._toolTip.setDarkTheme(True)
        menubar = self.menuBar()
        
        menubar.setFont(QFont("Arial", 14))  # 设置整个菜单栏字体为 "Segoe UI" 且大小为 12
        fileMenu = menubar.addMenu("File")
        editMenu = menubar.addMenu("Edit")
        toolMenu = menubar.addMenu("Tools")
        setMenu = menubar.addMenu("Settings")
        
        font = QFont("DejaVu Sans", 12)  # 字体设置为微软雅黑，大小为12
        openFileAction = QAction("Open File", self)
        openFileAction.setFont(font)
        openFileAction.triggered.connect(self.openFile)
        fileMenu.addAction(openFileAction)
        
        openDirAction = QAction("Open Dir", self)
        openDirAction.setFont(font)
        openDirAction.triggered.connect(self.openFolder)
        fileMenu.addAction(openDirAction)

#         saveDataAction = QAction("Save Annotations", self)
#         saveDataAction.setFont(font)
#         saveDataAction.triggered.connect(self.saveAnnotations)
#         fileMenu.addAction(saveDataAction)

        loadDataAction = QAction("Load Annotations", self)
        loadDataAction.setFont(font)
        loadDataAction.triggered.connect(self.loadAnnotations)
        fileMenu.addAction(loadDataAction)

        setLabelAction = QAction("Set Label", self)
        setLabelAction.setFont(font)
        setLabelAction.triggered.connect(self.setLabel)
        editMenu.addAction(setLabelAction)
        
#         segmentAction = QAction("Image Segment", self)
#         segmentAction.setFont(font)
#         segmentAction.triggered.connect(self.segment_image)
#         toolMenu.addAction(segmentAction)
        
        semanticAction = QAction("LiDAR Segment", self)
        semanticAction.setFont(font)
        semanticAction.triggered.connect(self.semantic_segment)
        toolMenu.addAction(semanticAction)
        
#         opticalAction = QAction("Optical Flow", self)
#         opticalAction.setFont(font)
#         opticalAction.triggered.connect(self.optical_flow)
#         toolMenu.addAction(opticalAction)

#         autoAnnotateAction = QAction("Auto Annotate", self)
#         autoAnnotateAction.setFont(font)
#         autoAnnotateAction.triggered.connect(self.auto_annotate)
#         toolMenu.addAction(autoAnnotateAction)

        repairAction = QAction("Repair Mask", self)
        repairAction.setFont(font)
        repairAction.triggered.connect(self.enterRepairMode)
        toolMenu.addAction(repairAction)

        propagateAction = QAction("Propagate Mask (SAM 2)", self)
        propagateAction.setFont(font)
        propagateAction.triggered.connect(self.propagate_mask_sam2)
        toolMenu.addAction(propagateAction)

        viewMenu = menubar.addMenu("View")
        repairToolbarAction = QAction("Repair Toolbar", self)
        repairToolbarAction.setFont(font)
        repairToolbarAction.setCheckable(True)
        repairToolbarAction.toggled.connect(self._toggle_repair_toolbar)
        viewMenu.addAction(repairToolbarAction)
        self._repairToolbarAction = repairToolbarAction

        settingsAction = QAction("Parameters", self)
        settingsAction.setFont(font)
        settingsAction.triggered.connect(self.show_settings_dialog)
        setMenu.addAction(settingsAction)

        mainWidget = QWidget()
        self.setCentralWidget(mainWidget)
        # mainLayout = QHBoxLayout()
        # mainWidget.setLayout(mainLayout)
        mainLayout = QSplitter(Qt.Horizontal)
        mainWidget.setLayout(QHBoxLayout())
        mainWidget.layout().addWidget(mainLayout)
            
        leftPanelContainer = QWidget()
        leftPanelContainer.setFixedWidth(120)  # 你可以根据需要调整宽度
        leftPanel = QVBoxLayout()
        leftPanelContainer.setLayout(leftPanel)
        # 设置左边布局的最小宽度
        
        self.btnOpenFolder = QPushButton() # Open Dir
        self.btnOpenFolder.setIcon(QIcon(os.path.join(icon_dir, 'Dir.png')))  # 设置图标路径
        self.btnOpenFolder.setIconSize(QSize(50, 50) )  # 设置图标的大小 (宽度, 高度)
        self.btnOpenFolder.setStyleSheet("background: transparent; border: none;") # 设置按钮背景透明
        self.btnOpenFolder.setToolTip('Open Directory')
        self.btnOpenFolder.setToolTipDuration(1000)
        self.btnOpenFolder.installEventFilter(self)
        self._toolTip.hide()       
        self.btnOpenFolder.clicked.connect(self.openFolder)
        leftPanel.addWidget(self.btnOpenFolder)
        

        self.btnOpenFile = QPushButton() # Open File
        self.btnOpenFile.setIcon(QIcon(os.path.join(icon_dir, 'File.png'))) # 设置图标路径
        self.btnOpenFile.setIconSize(QSize(50, 50))  # 设置图标的大小 (宽度, 高度)
        self.btnOpenFile.setStyleSheet("background: transparent; border: none;") # 设置按钮背景透明
        self.btnOpenFile.setToolTip('Open File')
        self.btnOpenFile.setToolTipDuration(1000)
        self.btnOpenFile.installEventFilter(self)
        self._toolTip.hide()  
        self.btnOpenFile.clicked.connect(self.openFile)
        leftPanel.addWidget(self.btnOpenFile)

        self.btnSetLabel = QPushButton() # Set Label
        self.btnSetLabel.setIcon(QIcon(os.path.join(icon_dir, 'Label.png')))  # 设置图标路径
        self.btnSetLabel.setIconSize(QSize(50, 50))  # 设置图标的大小 (宽度, 高度)
        self.btnSetLabel.setStyleSheet("background: transparent; border: none;") # 设置按钮背景透明
        self.btnSetLabel.setToolTip('Set Label')
        self.btnSetLabel.setToolTipDuration(1000)
        self.btnSetLabel.installEventFilter(self)
        self._toolTip.hide()  
        self.btnSetLabel.clicked.connect(self.setLabel)
        leftPanel.addWidget(self.btnSetLabel)
    
#         self.btnSave = QPushButton() # Save Annotations
#         self.btnSave.setIcon(QIcon(os.path.join(icon_dir, 'Save.png')))  # 设置图标路径
#         self.btnSave.setIconSize(QSize(50, 50))  # 设置图标的大小 (宽度, 高度)
#         self.btnSave.setStyleSheet("background: transparent; border: none;") # 设置按钮背景透明
#         self.btnSave.setToolTip('Save Label')
#         self.btnSave.setToolTipDuration(1000)
#         self.btnSave.installEventFilter(self)
#         self._toolTip.hide()  
#         self.btnSave.clicked.connect(self.saveAnnotations)
#         leftPanel.addWidget(self.btnSave)
        
#         self.btnSegment = QPushButton() # Image Segment
#         self.btnSegment.setIcon(QIcon(os.path.join(icon_dir, 'meta.png')))  # 设置图标路径
#         self.btnSegment.setIconSize(QSize(50, 50))  # 设置图标的大小 (宽度, 高度)
#         self.btnSegment.setStyleSheet("background: transparent; border: none;") # 设置按钮背景透明
#         self.btnSegment.setToolTip('SAM')
#         self.btnSegment.setToolTipDuration(1000)
#         self.btnSegment.installEventFilter(self)
#         self._toolTip.hide()  
#         self.btnSegment.clicked.connect(self.segment_image)
#         leftPanel.addWidget(self.btnSegment)

        self.btnSegment2D = QPushButton() # 2D Generative Segment
        self.btnSegment2D.setIcon(QIcon(os.path.join(icon_dir, '2D.png')))
        self.btnSegment2D.setIconSize(QSize(50, 50))
        self.btnSegment2D.setStyleSheet("background: transparent; border: none;")
        self.btnSegment2D.setToolTip('2D Segment')
        self.btnSegment2D.setToolTipDuration(1000)
        self.btnSegment2D.installEventFilter(self)
        self._toolTip.hide()
        self.btnSegment2D.clicked.connect(self.segment_2d)
        leftPanel.addWidget(self.btnSegment2D)

        self.btnSemantic = QPushButton() # 3D LiDAR Segment
        self.btnSemantic.setIcon(QIcon(os.path.join(icon_dir, '3D.png')))
        self.btnSemantic.setIconSize(QSize(50, 50))
        self.btnSemantic.setStyleSheet("background: transparent; border: none;")
        self.btnSemantic.setToolTip('3D Segment')
        self.btnSemantic.setToolTipDuration(1000)
        self.btnSemantic.installEventFilter(self)
        self._toolTip.hide()
        self.btnSemantic.clicked.connect(self.semantic_segment)
        leftPanel.addWidget(self.btnSemantic)
        
#         self.btnOptical = QPushButton() # Optical Flow
#         self.btnOptical.setIcon(QIcon(os.path.join(icon_dir, 'Optical.png')))  # 设置图标路径
#         self.btnOptical.setIconSize(QSize(50, 50))  # 设置图标的大小 (宽度, 高度)
#         self.btnOptical.setStyleSheet("background: transparent; border: none;") # 设置按钮背景透明
#         self.btnOptical.setToolTip('Optical Flow')
#         self.btnOptical.setToolTipDuration(1000)
#         self.btnOptical.installEventFilter(self)
#         self._toolTip.hide()  
#         self.btnOptical.clicked.connect(self.optical_flow)
#         leftPanel.addWidget(self.btnOptical)
        

        
        # 👇 添加“手型”按钮（拖动图片）
       
        self.btnMoveImage = QPushButton()
        self.btnMoveImage.setIcon(QIcon(os.path.join(icon_dir, 'hand.png')))  # 替换成你的图标路径
        self.btnMoveImage.setIconSize(QSize(50, 50))
        self.btnMoveImage.setStyleSheet("background: transparent; border: none;")
        self.btnMoveImage.setToolTip("Drag Image")
        self.btnMoveImage.setToolTipDuration(1000)
        self.btnMoveImage.setCheckable(True)
        self.btnMoveImage.installEventFilter(self)
        self.btnMoveImage.clicked.connect(self.toggleDragMode)
        leftPanel.addWidget(self.btnMoveImage)  # 添加到 leftPanel 最前面或指定位置  

        # 自动标注按钮
#         self.btnAutoAnnotate = QPushButton()
#         self.btnAutoAnnotate.setIcon(QIcon(os.path.join(icon_dir, 'Auto.png')))
#         self.btnAutoAnnotate.setIconSize(QSize(50, 50))
#         self.btnAutoAnnotate.setStyleSheet("background: transparent; border: none;")
#         self.btnAutoAnnotate.setToolTip('Auto Annotate')
#         self.btnAutoAnnotate.setToolTipDuration(1000)
#         self.btnAutoAnnotate.installEventFilter(self)
#         self._toolTip.hide()
#         self.btnAutoAnnotate.clicked.connect(self.auto_annotate)
#         leftPanel.addWidget(self.btnAutoAnnotate)
        
        
        
        #  添加“齿轮”按钮（设置参数）
         
        self.btnSettings = QPushButton()
        self.btnSettings.setIcon(QIcon(os.path.join(icon_dir, 'setting.png')))  # 替换成你的图标路径
        self.btnSettings.setIconSize(QSize(50, 50))
        self.btnSettings.setStyleSheet("background: transparent; border: none;")
        self.btnSettings.setToolTip("Settings")
        self.btnSettings.setToolTipDuration(1000)
        self.btnSettings.setCheckable(True)
        self.btnSettings.installEventFilter(self)
        self._toolTip.hide() 
        self.btnSettings.clicked.connect(self.show_settings_dialog)
        leftPanel.addWidget(self.btnSettings)  # 添加到 leftPanel 最前面或指定位置


        mainLayout.addWidget(leftPanelContainer)
        
        # 创建一个容器，把 imageFrame 和 labelList 组织成垂直布局
        centerContainer = QWidget()
        centerLayout = QVBoxLayout()
        centerLayout.setContentsMargins(0, 0, 0, 0)
        centerLayout.setSpacing(0)
        centerContainer.setLayout(centerLayout)
        mainLayout.addWidget(centerContainer)
                
        # 创建中央面板（用于显示图片）
        # 图像显示区域
        self.imageFrame = QScrollArea()
        self.imageFrame.setWidgetResizable(True)
        self.imageFrame.setStyleSheet("background-color: white;")
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.imageFrame.setWidget(self.image_label)

        centerLayout.addWidget(self.imageFrame, stretch=1)

        # 添加缩放滑动条
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(1, 300)  # 缩放范围从 1% 到 300%
        self.zoom_slider.setValue(100)     # 默认100%比例
        self.zoom_slider.valueChanged.connect(self.zoomImage)
        self.zoom_slider.sliderReleased.connect(self._zoom_apply_smooth)
        centerLayout.addWidget(self.zoom_slider)       
        

        # 标签区域
        self.labelList = FlowLayout()
        self.labelList.setContentsMargins(0, 0, 0, 0)  # 左、上、右、下边距，20 表示上边距
        labelListWidget = QWidget()
        labelListWidget.setLayout(self.labelList)
        labelListWidget.setFixedHeight(310)  # 可根据需求修改高度
        labelListWidget.setStyleSheet("background-color: #DDDDDD; border-top: 0px solid gray;")

        centerLayout.addWidget(labelListWidget)  # labelList 在底部


        # Image Files Dock
        self.imageFileList = QListWidget()
        self.imageFileList.itemClicked.connect(lambda item: self.openImageFromList(item, self.folderPath))
        imageFilesDock = QDockWidget("Image Files", self)
        imageFilesDock.setWidget(self.imageFileList)
        imageFilesDock.setFont(QFont("Arial", 12))
        imageFilesDock.setFeatures(QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetMovable)
        self.addDockWidget(Qt.RightDockWidgetArea, imageFilesDock)

        # Visible Files Dock (替换原 Annotation Files)
        self.visibleFileList = QListWidget()
        self.visibleFileList.itemClicked.connect(self._onVisibleFileClicked)
        # 兼容旧调用：fileList 仍存在但指向同一控件
        self.fileList = self.visibleFileList
        visibleFilesDock = QDockWidget("Visible Files", self)
        visibleFilesDock.setWidget(self.visibleFileList)
        visibleFilesDock.setFont(QFont("Arial", 12))
        visibleFilesDock.setFeatures(QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetMovable)
        self.addDockWidget(Qt.RightDockWidgetArea, visibleFilesDock)

        # 双 PointCloud 视图：Fused / Image
        self.fusedPCWidget = PointCloudWidget()
        self.fusedPCWidget.setMinimumWidth(50)
        self.fusedPCWidget.setVisible(True)
        self.imagePCWidget = PointCloudWidget()
        self.imagePCWidget.setMinimumWidth(50)
        self.imagePCWidget.setVisible(True)
        # 兼容旧代码：默认指向 fused
        self.pointCloudWidget = self.fusedPCWidget

        self._viewStack = QStackedWidget()
        self._viewStack.addWidget(self.fusedPCWidget)   # index 0
        self._viewStack.addWidget(self.imagePCWidget)   # index 1
        self._viewStack.setCurrentIndex(0)

        viewContainer = QWidget()
        viewContainer.setMinimumWidth(50)
        viewLayout = QVBoxLayout(viewContainer)
        viewLayout.setContentsMargins(0, 0, 0, 0)

        radioRow = QHBoxLayout()
        radioRow.setContentsMargins(4, 2, 4, 0)
        self._radioPointCloud = QRadioButton("Fused PointCloud")
        self._radioImageSeg   = QRadioButton("Image PointCloud")
        self._radioPointCloud.setChecked(True)
        self._viewBtnGroup = QButtonGroup(self)
        self._viewBtnGroup.addButton(self._radioPointCloud, 0)
        self._viewBtnGroup.addButton(self._radioImageSeg, 1)
        self._viewBtnGroup.buttonClicked[int].connect(self._onViewRadioClicked)
        radioRow.addWidget(self._radioPointCloud)
        radioRow.addWidget(self._radioImageSeg)
        radioRow.addStretch()
        viewLayout.addLayout(radioRow)
        viewLayout.addWidget(self._viewStack)

        pointCloudDock = QDockWidget("", self)
        pointCloudDock.setWidget(viewContainer)
        pointCloudDock.setFeatures(QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetMovable)
        self.addDockWidget(Qt.RightDockWidgetArea, pointCloudDock)
        pointCloudDock.topLevelChanged.connect(self._onPointCloudDockFloat)

        # 初始化默认标签
        config = LabelConfig(self.config.label_config)
        for item in config.get_labels():
            name = item["name"]
            r, g, b = item.get("color", [128, 128, 128])  # 默认 gray
            color = QColor(r, g, b)
            self.labels[name] = color
            self.addLabelButton(name, color)
        # 缓存 id-indexed RGB 颜色表 + name->id 映射，用于 Repair Mask overlay
        try:
            _items = config.get_labels()
            _max_id = max(int(it.get("id", 0)) for it in _items) if _items else 0
            self._label_colormap = np.zeros((_max_id + 1, 3), dtype=np.uint8)
            self._label_name_to_id = {}
            for it in _items:
                _r, _g, _b = it.get("color", [128, 128, 128])
                _id = int(it.get("id", 0))
                self._label_colormap[_id] = (int(_r), int(_g), int(_b))
                self._label_name_to_id[it.get("name", "")] = _id
        except Exception:
            self._label_colormap = np.zeros((1, 3), dtype=np.uint8)
            self._label_name_to_id = {}

    def _onPointCloudDockFloat(self, floating):
        if self._viewBtnGroup.checkedId() != 0:
            return

        self.pointCloudWidget.setVisible(True)
        self.pointCloudWidget.rebuildGlView()
        self._schedulePointCloudReplot(0)

    def _schedulePointCloudReplot(self, attempt=0):
        if self._viewBtnGroup.checkedId() != 0:
            return

        w = self.pointCloudWidget.glView
        self.pointCloudWidget.setVisible(True)
        w.setVisible(True)

        size_ready = w.width() > 1 and w.height() > 1
        valid_ready = False
        try:
            valid_ready = w.isValid()
        except Exception:
            valid_ready = False

        if not (size_ready and valid_ready):
            if attempt < 20:
                QTimer.singleShot(80, lambda a=attempt + 1: self._schedulePointCloudReplot(a))
            return

        size = w.size()
        w.resize(size.width() + 1, size.height())
        w.resize(size)

        self.pointCloudWidget.replot()
        w.update()

        if attempt == 0:
            QTimer.singleShot(80, lambda: self._schedulePointCloudReplot(1))

    def toggleDragMode(self):
        self.drag_mode = self.btnMoveImage.isChecked()
        if self.drag_mode:
            self.image_label.setCursor(Qt.OpenHandCursor)
        else:
            self.image_label.setCursor(Qt.ArrowCursor)

    def mouseMoveEvent(self, event):
        if self.drag_mode and self._drag_pos:
            delta = event.globalPos() - self._drag_pos
            self._drag_pos = event.globalPos()
            hbar = self.imageFrame.horizontalScrollBar()
            vbar = self.imageFrame.verticalScrollBar()
            # block hbar to avoid double repaint; vbar.setValue triggers single repaint
            hbar.blockSignals(True)
            hbar.setValue(hbar.value() - delta.x())
            hbar.blockSignals(False)
            vbar.setValue(vbar.value() - delta.y())

    def mouseReleaseEvent(self, event):
        self._drag_pos = None

    def zoomImage(self, value):
        if self.image_label.pixmap() and self.current_file:
            self.scale_factor = value / 100.0
            self._zoom_apply_fast()
            self._zoom_smooth_timer.start()

    def _zoom_apply_fast(self):
        base = getattr(self, "original_pixmap", None)
        if base is None:
            return
        scaled = base.scaled(base.size() * self.scale_factor,
                              Qt.KeepAspectRatio, Qt.FastTransformation)
        painter = QPainter(scaled)
        for entry in self.click_data:
            x, y = entry["pos"]
            x = int(x * self.scale_factor)
            y = int(y * self.scale_factor)
            label = entry["label"]
            color = self.labels.get(label, QColor("red"))
            pen = QPen(color)
            pen.setWidth(2)
            painter.setPen(pen)
            painter.setBrush(color)
            painter.drawEllipse(QPoint(x, y), 7, 7)
        painter.end()
        self.image_label.setPixmap(scaled)

    def _zoom_apply_smooth(self):
        self._zoom_smooth_timer.stop()
        if self.current_file:
            self.updateImageWithPoints(self.current_file)


    def eventFilter(self, obj, e: QEvent):
        if obj is self:
            return super().eventFilter(obj, e)

        # Repair mode hijacks mouse events on the image label
        if getattr(self, "_in_repair_mode", False) and obj is self.image_label:
            et = e.type()
            if et == QEvent.MouseButtonPress:
                self._repair_mouse_press(e); return True
            if et == QEvent.MouseMove:
                self._repair_mouse_move(e); return True
            if et == QEvent.MouseButtonRelease:
                self._repair_mouse_release(e); return True

        tip = self._toolTip
        if e.type() == QEvent.Enter:
            tip.setText(obj.toolTip())
            tip.setDuration(obj.toolTipDuration())

            pos = obj.mapTo(self, QPoint(0, 0))
            x = pos.x() + obj.width()//2 - tip.width()//2
            y = pos.y() - 5 - tip.height()

            # adjust postion to prevent tooltips from appearing outside the window
            x = min(max(5, x), self.width() - tip.width() - 5)
            y = min(max(5, y), self.height() - tip.height() - 5)

            tip.move(x, y)
            tip.show()
        elif e.type() == QEvent.Leave:
            tip.hide()
        elif e.type() == QEvent.ToolTip:
            return True

        return super().eventFilter(obj, e)

    def show_settings_dialog(self):
        # 弹出设置对话框
        dialog = SettingsDialog(self.config, self)
        # 拖动 α 滑块时实时重画主图叠加
        dialog.alphaChanged.connect(self._on_overlay_alpha_changed)
        if dialog.exec_() == QDialog.Accepted:
            # 使用 PathConfig 类加载和更新路径配置
            cfg = ParameterConfig(self.config.parameter_config)
            cfg.update(dialog.get_inputs(), deep=True)
            # 同步到运行中配置
            try:
                self.config.seg_overlay_alpha = float(cfg.get("seg_overlay_alpha", 0.5))
            except Exception:
                pass
            # 保存到原始 YAML 文件
            cfg.save(create_missing_dirs=True)

    def _on_overlay_alpha_changed(self, alpha):
        try:
            self.config.seg_overlay_alpha = float(alpha)
        except Exception:
            return
        if getattr(self, "current_file", None):
            self.loadImage(self.current_file)

    
    def openFile(self):
        options = QFileDialog.Options()
        filePath, _ = QFileDialog.getOpenFileName(
            self, "打开图片", ".",
            "Images (*.png *.jpg *.jpeg *.bmp *.gif)", options=options)
        
        self.current_file = filePath
        if filePath:
            # Populate right panel lists
            self.populateFile(filePath)
            self.loadImage(filePath)

    def openFolder(self):
        self.folderPath = QFileDialog.getExistingDirectory(self, "Open Dir", "")
        if self.folderPath:
            self.populateDir(self.folderPath)
            self._populateAnnotationFiles()
            
    def populateFile(self,filePath):
        self.imageFileList.clear()
        self.fileList.clear()
        # Only add the specified image file to the imageFileList
        image_file = os.path.basename(filePath)  # Get the image file name (basename)
        item = QListWidgetItem(image_file)
        item.setFont(QFont("Arial", 12))  # 将字体应用于 QListWidgetItem
        self.imageFileList.addItem(item)
        
    def populateDir(self,folder):
        self.imageFileList.clear()
        self.fileList.clear()
        for file in sorted(os.listdir(folder)):
            if file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif")):
                item = QListWidgetItem(file)
                item.setFont(QFont("Arial", 12))  # 将字体应用于 QListWidgetItem
                self.imageFileList.addItem(item)
            else:
                pass # TODO




    def image_to_velodyne_path(self,image_path: str) -> str:
        """
        将任意 .../image_k/xxxx.png → .../velodyne/xxxx.bin
        要求：路径中必须包含 image_0~image_5，且返回的 .bin 用于后续存在性检查。
        """
        p = Path(image_path)
        parts = list(p.parts)
        for i, name in enumerate(parts):
            if re.fullmatch(r"image_\d+", name):  # 匹配 image_0~image_5
                parts[i] = "velodyne"
                return str(Path(*parts).with_suffix(".bin"))
        raise ValueError(f"路径中未找到 image_k 目录：{image_path}")


    def show_error_dialog(self, parent, title: str, text: str, informative: str = "", detail: str = ""):
        mbox = QMessageBox(parent)
        mbox.setIcon(QMessageBox.Critical)
        mbox.setWindowTitle(title)
        mbox.setText(text)
        if informative:
            mbox.setInformativeText(informative)
        if detail:
            mbox.setDetailedText(detail)
        mbox.addButton(QMessageBox.Ok)
        mbox.exec_()  # 若你用 PyQt6，这里改为 mbox.exec()



    def loadImage(self, filePath, is_current_file=True):
        # 显示图片：若有 raw 2D 标签 .npy，则按 α 半透明叠加
        self.original_pixmap = self._buildOverlayPixmap(filePath, is_current_file)
        scaled_pixmap = self.original_pixmap.scaled(
            self.original_pixmap.size() * self.scale_factor,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled_pixmap)
        self.image_label.mousePressEvent = self.imageClick

        # 更新叠加点：当前帧(与点云绑定)才用 self.current_file；临时结果用传入的 filePath
        target_for_overlay = self.current_file if is_current_file else filePath
        if target_for_overlay:
            self.updateImageWithPoints(target_for_overlay)

        # —— 仅当这是“当前帧图片”时，尝试加载同名点云 —— #
        if is_current_file and self.current_file:
            try:
                pcd_path = self.image_to_velodyne_path(self.current_file)  # 通用映射，不再写死 image_2
                if not os.path.exists(pcd_path):
                    raise FileNotFoundError(f"未找到对应点云文件：{pcd_path}")

                self.loadPoint(pcd_path)  # 成功则显示点云

            except (ValueError, FileNotFoundError) as e:
                # 弹出错误对话框，并隐藏点云窗口（保持 UI 一致）
                self.show_error_dialog(
                    parent=self,
                    title="点云文件缺失",
                    text="无法加载与当前图片同名的点云文件。",
                    informative=str(e),
                    detail=(
                        "请确认：\n"
                        "1) velodyne 目录与 image_k 目录同级；\n"
                        "2) 点云文件名与图片文件名一致（仅扩展名不同）；\n"
                        "   例如：\n"
                        "   /.../image_2/000000.png\n"
                        "   /.../velodyne/000000.bin"
                    )
                )
                self.pointCloudWidget.setVisible(False)

            
    def _onViewRadioClicked(self, idx):
        self._viewStack.setCurrentIndex(idx)
        # idx 0: Fused, idx 1: Image
        target = self.fusedPCWidget if idx == 0 else self.imagePCWidget
        self.pointCloudWidget = target
        target.setVisible(True)
        try:
            target.replot()
        except Exception:
            pass

    def loadPoint(self, pcd_path):
        # 历史接口：现在统一走 _refreshPointClouds
        self._refreshPointClouds()

    def _loadImageSeg(self):
        # ImageSegWidget 已从主面板移除（仅保留类定义以兼容旧入口）。
        return

    def updateImageWithPoints(self, filePath):
        base_pixmap = getattr(self, "original_pixmap", None) or QPixmap(filePath)
        scaled_pixmap = base_pixmap.scaled(
            base_pixmap.size() * self.scale_factor,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        painter = QPainter(scaled_pixmap)
        for entry in self.click_data:
            x, y = entry["pos"]  # 原始图像下的坐标
            x = int(x * self.scale_factor)
            y = int(y * self.scale_factor)
            label = entry["label"]
            color = self.labels.get(label, QColor("red"))
            pen = QPen(color)
            pen.setWidth(2)
            painter.setPen(pen)
            painter.setBrush(color)
            painter.drawEllipse(QPoint(x, y), 7, 7)
        painter.end()

        self.image_label.setPixmap(scaled_pixmap)


    def openImageFromList(self, item, folder):
        filePath = os.path.join(folder, item.text())
        self.current_file = filePath

        try:
            # 尝试通过数据库解析标注路径
            scatter_label_path = self.ann_index.resolve(filePath)
            with open(scatter_label_path, 'r', encoding='utf-8') as f:
                self.click_data = json.load(f)
        except FileNotFoundError:
            # 找不到映射：不报错，直接置空标注并继续加载图片
            self.click_data = []
        except Exception as e:
            # 其他异常也不打断流程（可按需打印日志）
            # print(f"[WARN] 加载标注失败: {e}")
            self.click_data = []

        self.loadImage(filePath)
        self._refreshPointClouds()
        self._refreshVisibleFiles()



    def setLabel(self):
        dialog = LabelDialog(self, config=self.config)
        if dialog.exec_() == QDialog.Accepted:
            self.labels.clear()
            self.active_label = None
            while self.labelList.count():
                child = self.labelList.takeAt(0)
                if child.widget():
                    child.widget().deleteLater()

            new_labels = dialog.getLabels()
            config = LabelConfig(self.config.label_config)
            config.update_label(new_labels) # 更新配置文件
            for name, color in new_labels.items():
                self.labels[name] = color
                self.addLabelButton(name, color)

    def addLabelButton(self, name, color):
        btn = QPushButton(name)
        btn.setStyleSheet(f"""
                            QPushButton {{
                            background-color: {color.name()};
                            color: white;
                            border: none;
                            font-size: 22px;
                            font-family: "Noto Sans CJK SC";
                            border-radius: 10px;      /* 圆角半径，可调 */
                            padding: 5px 10px;        /* 内边距，使按钮不显得紧凑 */
                            }}
                            QPushButton:hover {{
                            background-color: {color.lighter(120).name()};
                            }}
                        """)
        btn.setFixedSize(160, 70)  # 设置每个 label 按钮的大小
        btn.clicked.connect(lambda _, n=name: self.setActiveLabel(n))
        self.labelList.addWidget(btn)

    def setActiveLabel(self, label):
        self.active_label = label
        self.statusBar().showMessage(f"Current label: {label}", 3000)

    def removeLabelAtPosition(self, index):
        # 从 click_data 中删除指定位置的点
        removed_data = self.click_data.pop(index)
        print(f"Removed label: {removed_data}")

        # 更新图像上的点
        self.updateImageWithPoints(self.current_file)


    def imageClick(self, event):
        
        if self.drag_mode and event.button() == Qt.LeftButton:
            self._drag_pos = event.globalPos()
            return  # 拖动时不处理点标注
        
        if not self.active_label:
            QMessageBox.warning(self, "No Label", "Please select a label first!")
            return

        label_size = self.image_label.size()            # QLabel 实际尺寸
        pixmap = self.image_label.pixmap()
        if pixmap is None:
            return
        pixmap_size = pixmap.size()                     # 当前 pixmap 的缩放后尺寸

        # 计算 QLabel 中图像的居中偏移（白边）
        x_offset = max(0, (label_size.width() - pixmap_size.width()) / 2)
        y_offset = max(0, (label_size.height() - pixmap_size.height()) / 2)

        # 鼠标坐标减去偏移，即为 pixmap 内部坐标
        x_in_pixmap = event.pos().x() - x_offset
        y_in_pixmap = event.pos().y() - y_offset

        # 超出图像区域则不处理
        if x_in_pixmap < 0 or y_in_pixmap < 0 or \
        x_in_pixmap >= pixmap_size.width() or y_in_pixmap >= pixmap_size.height():
            print("Click out of image bounds")
            return

        # 缩放后的坐标 → 原图坐标
        scale_x = pixmap_size.width() / self.original_pixmap.width()
        scale_y = pixmap_size.height() / self.original_pixmap.height()
        x = int(x_in_pixmap / scale_x)
        y = int(y_in_pixmap / scale_y)

        # 判断是否点击已存在点
        for i, data in enumerate(self.click_data):
            if abs(data["pos"][0] - x) < 10 and abs(data["pos"][1] - y) < 10:
                reply = QMessageBox.question(self, "Undo Click", "Do you want to remove this label?",
                                            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if reply == QMessageBox.Yes:
                    self.removeLabelAtPosition(i)
                    return

        self.click_data.append({"pos": (x, y), "label": self.active_label})
        print(f"Clicked at: ({x}, {y}) -> Label: {self.active_label}")
        self.updateImageWithPoints(self.current_file)

#     def saveAnnotations(self):
#         if not self.click_data:
#             QMessageBox.warning(self, "No Data", "No annotations to save!")
#             return

#         try:
            # 推荐默认文件名（例：04_cam2_000000.json）
#             default_name = self.ann_index.default_json_name(self.current_file)
#         except Exception as e:
#             QMessageBox.critical(self, "Save Error", f"生成默认文件名失败：\n{e}")
#             return

        # 统一保存目录 = config.scatter_label
#         folder = getattr(self.config, "scatter_label", os.path.dirname(self.current_file))
#         os.makedirs(folder, exist_ok=True)



#         try:
            # 已有映射则覆盖原 JSON，并自动更新数据库记录
#             save_path = self.ann_index.update(self.current_file, self.click_data)
#         except FileNotFoundError:
            # 首次保存：用默认命名与 labels_root，写文件并入库
#             save_path = self.ann_index.save(self.current_file, self.click_data)
#         except Exception as e:
#             QMessageBox.critical(self, "Save Error", f"保存失败：\n{e}")
#             return

#         self.statusBar().showMessage(f"Annotation saved: {save_path}", 5000)



        # 刷新 Annotation Files 列表
#         self._populateAnnotationFiles()


    def loadAnnotations(self):
        load_path, _ = QFileDialog.getOpenFileName(self, "Load Annotations", "", "JSON Files (*.json)")
        if load_path:
            with open(load_path, 'r') as f:
                self.click_data = json.load(f)
            self.updateImageWithPoints(self.current_file)
            QMessageBox.information(self, "Loaded", f"Loaded annotations from {load_path}")

    def _populateAnnotationFiles(self):
        # v2.0.0: Annotation Files dock 已被 Visible Files dock 替换。
        # 保留方法签名以兼容 saveAnnotations / optical_flow 等旧调用，但不再向 fileList 写入。
        return

    def _populateAnnotationFiles_legacy(self):
        self.fileList.clear()
        ref_image = self.current_file
        if not ref_image and self.imageFileList.count() > 0 and self.folderPath:
            ref_image = os.path.join(self.folderPath, self.imageFileList.item(0).text())
        if not ref_image:
            return

        # 当前图片对应的标注文件名（用于高亮）
        current_json = None
        if self.current_file:
            try:
                current_json = self.ann_index.default_json_name(self.current_file)
            except Exception:
                pass

        json_rels = self.ann_index.list_annotations(ref_image)
        for rel in json_rels:
            basename = os.path.basename(rel)

            # 自定义行 widget: [Label] [✕ Button]
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(4, 0, 4, 0)
            row_layout.setSpacing(4)

            label = QLabel(basename)
            label.setStyleSheet("font: 12pt Arial;")
            label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

            del_btn = QPushButton("✕")
            del_btn.setFixedSize(22, 22)
            del_btn.setStyleSheet(
                "QPushButton { color: white; background: #E74C3C; border: none; border-radius: 3px; font-weight: bold; }"
                "QPushButton:hover { background: #C0392B; }"
            )
            del_btn.clicked.connect(lambda checked, b=basename: self._deleteAnnotation(b))

            row_layout.addWidget(label)
            row_layout.addWidget(del_btn)

            # 高亮当前图片对应的标注
            if current_json and basename == current_json:
                row_widget.setStyleSheet("background-color: #3399FF;")
                label.setStyleSheet("font: 12pt Arial; color: white;")

            item = QListWidgetItem()
            item.setSizeHint(QSize(row_widget.sizeHint().width(), 24))
            self.fileList.addItem(item)
            self.fileList.setItemWidget(item, row_widget)

    def _deleteAnnotation(self, json_basename):
        ref_image = self.current_file
        if not ref_image and self.imageFileList.count() > 0 and self.folderPath:
            ref_image = os.path.join(self.folderPath, self.imageFileList.item(0).text())
        if not ref_image:
            return

        self.ann_index.delete_annotation(json_basename, ref_image)

        # 如果删的是当前图片的标注，清空画面上的标注点
        if self.current_file:
            try:
                cur_json = self.ann_index.default_json_name(self.current_file)
                if cur_json == json_basename:
                    self.click_data = []
                    self.updateImageWithPoints(self.current_file)
            except Exception:
                pass

        self._populateAnnotationFiles()
        self.statusBar().showMessage(f"Deleted annotation: {json_basename}", 3000)

    def load_ply_file(self, ply_path):
        if os.path.exists(ply_path):
            # 使用plyfile库读取PLY文件
            ply_data = PlyData.read(ply_path)

            # 获取XYZ和RGB信息
            xyz = np.vstack([ply_data['vertex']['x'], ply_data['vertex']['y'], ply_data['vertex']['z']]).T
            colors = np.vstack([ply_data['vertex']['red'], ply_data['vertex']['green'], ply_data['vertex']['blue']]).T

            # 在PointCloudWidget中显示点云
            self.pointCloudWidget.plotPointCloud(xyz, colors)

            # 确保显示
            self.pointCloudWidget.setVisible(True)
        else:
            print(f"PLY文件 {ply_path} 不存在")            
            
            
#     def segment_image(self):
#         if not getattr(self, 'current_file', None) or not os.path.exists(self.current_file):
#             QMessageBox.warning(self, "No Image", "Please open an image first!")
#             return
#         sam = SAMWrapper(self.config.sam_checkpoint)
#         save_path = sam.segment_to_file(self.current_file)
#         self.loadImage(save_path, is_current_file=False)
#         QMessageBox.information(self, "Segmentation", f"Segmented image saved and loaded from:\n{save_path}")

#     def optical_flow(self):
        
#         if not getattr(self, 'current_file', None):
#             return
#         try:
#             self.statusBar().showMessage("Running Optical Flow...")
#             QApplication.processEvents()
#             run_optical_flow(self.current_file, self.config, self)
#             self.statusBar().showMessage("Optical flow propagation completed!", 5000)
#             self._populateAnnotationFiles()
#         except Exception as e:
#             QMessageBox.critical(self, "Optical Flow Error", str(e))


#     def auto_annotate(self):
#         """使用 Grounding DINO 自动生成散点标注，追加到当前 click_data。"""
#         if not getattr(self, 'current_file', None) or not os.path.exists(self.current_file):
#             QMessageBox.warning(self, "No Image", "Please open an image first!")
#             return

#         label_names = list(self.labels.keys())
#         if not label_names:
#             QMessageBox.warning(self, "No Labels", "Please set labels first!")
#             return

#         try:
#             new_points = auto_annotator.detect(
#                 self.current_file, label_names, self.config
#             )
#         except (ImportError, FileNotFoundError) as e:
#             QMessageBox.critical(self, "Auto Annotate Error", str(e))
#             return
#         except Exception as e:
#             QMessageBox.critical(self, "Auto Annotate Error",
#                                  f"Grounding DINO inference failed:\n{e}")
#             return

#         if not new_points:
#             QMessageBox.information(self, "Auto Annotate",
#                                     "No instances detected in the current image.")
#             return

#         self.click_data.extend(new_points)
#         self.updateImageWithPoints(self.current_file)
#         QMessageBox.information(
#             self, "Auto Annotate",
#             f"Detected {len(new_points)} scatter points.\n"
#             f"Total annotations: {len(self.click_data)}\n\n"
#             "You can now review, add, or remove points manually."
#         )

    def _ask_frame_mode(self, title: str):
        """Show a dialog asking Single / Multi Frame. Returns 'single', 'multi', or None (cancel)."""
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.setMinimumWidth(320)
        dlg.setWindowFlags(dlg.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel("Select processing mode:"))
        rb_single = QRadioButton("Single Frame  (current frame only)")
        rb_multi  = QRadioButton("Multi Frame   (current frame → end of sequence)")
        rb_single.setChecked(True)
        layout.addWidget(rb_single)
        layout.addWidget(rb_multi)
        btn_row = QHBoxLayout()
        ok_btn     = QPushButton("OK")
        cancel_btn = QPushButton("Cancel")
        ok_btn.clicked.connect(dlg.accept)
        cancel_btn.clicked.connect(dlg.reject)
        btn_row.addStretch()
        btn_row.addWidget(ok_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)
        if dlg.exec_() != QDialog.Accepted:
            return None
        return 'single' if rb_single.isChecked() else 'multi'

    def segment_2d(self):
        """生成式 2D 分割：写出 seg2d_raw / 可视化 PNG / gen_dir。"""
        if not getattr(self, 'current_file', None):
            QMessageBox.warning(self, "No Image", "Please open an image first!")
            return
        save_dir_2d = ensure_dir_exists(self.config.label_2D, "2D 标签目录", parent=self)
        if not save_dir_2d:
            return
        if not getattr(self.config, "visible", ""):
            QMessageBox.warning(self, "No Visible Dir",
                                "Please set Visible directory in Settings → Storage first.")
            return

        mode = self._ask_frame_mode("2D Segment Mode")
        if mode is None:
            return

        if mode == 'single':
            self.btnSegment2D.setEnabled(False)
            self.statusBar().showMessage("2D Segment running...")
            pipeline = SemanticPipeline(self.config)
            self._sem2d_worker = _2DWorker(
                pipeline, self.current_file, self.ann_index, save_dir_2d,
            )
            self._sem2d_image_path = self.current_file
            self._sem2d_worker.finished.connect(self._on_2d_done)
            self._sem2d_worker.error.connect(self._on_2d_error)
            self._sem2d_worker.start()
        else:
            n = int(getattr(self.config, 'propagate_n_frames', 5))
            self._multi2d_worker = _Multi2DWorker(
                self.config, self.current_file, self.ann_index, save_dir_2d, n
            )
            dlg = _MultiProgressDialog(self._multi2d_worker, "Multi-Frame 2D Segment", self)
            self._multi2d_worker.start()
            dlg.exec_()
            processed = dlg.get_result()
            if processed:
                QMessageBox.information(
                    self, "Multi-Frame 2D Segment",
                    f"Completed: {len(processed)} frame(s) segmented."
                )
            self._refreshVisibleFiles()
            if self.current_file:
                try:
                    self.loadImage(self.current_file)
                except Exception:
                    pass

    def _on_2d_done(self, result: dict):
        self.btnSegment2D.setEnabled(True)
        fname = os.path.basename(self._sem2d_image_path)
        parts = [f"2D Segment done: {fname}"]
        if result.get("img_vis"):
            parts.append(f"vis -> {os.path.basename(result['img_vis'])}")
        if result.get("gen_dir"):
            parts.append(f"gen -> {os.path.basename(result['gen_dir'])}")
        self.statusBar().showMessage("  |  ".join(parts), 15000)
        if self.current_file:
            try:
                self.loadImage(self.current_file)
            except Exception:
                pass
        self._refreshVisibleFiles()

    def propagate_mask_sam2(self):
        """Propagate the current frame\'s seg2d_raw to the next N frames via SAM 2."""
        if not getattr(self, "current_file", None):
            QMessageBox.warning(self, "No Image", "Please open an image first!")
            return
        # Check source seg2d_raw exists
        try:
            self.ann_index.resolve_seg2d_raw(self.current_file)
        except FileNotFoundError:
            QMessageBox.warning(
                self, "No Seg2D Raw",
                "Run 2D Segment on this frame first to generate seg2d_raw.",
            )
            return
        # Ask for frame count (pre-fill from config)
        default_n = int(getattr(self.config, "propagate_n_frames", 5))
        n, ok = QInputDialog.getInt(
            self, "Propagate Mask (SAM 2)",
            "Number of subsequent frames to propagate to (1–10):",
            value=default_n, min=1, max=10,
        )
        if not ok:
            return
        frame_paths = self.ann_index.list_frames_after(self.current_file, n)
        if not frame_paths:
            QMessageBox.information(self, "No Next Frames",
                                    "No subsequent frames found in this sequence.")
            return
        save_dir = getattr(self.config, "label_2D", "")
        if not save_dir:
            QMessageBox.warning(self, "No Label Dir",
                                "Please configure label_2D directory in Settings → Storage.")
            return
        if not hasattr(self, "_temporal_propagator") or self._temporal_propagator is None:
            from .services.temporal_propagator import TemporalPropagator
            self._temporal_propagator = TemporalPropagator(self.config)
        self.statusBar().showMessage(f"SAM 2 propagating to {len(frame_paths)} frames...")
        self._temporal_worker = _TemporalWorker(
            self._temporal_propagator,
            self.current_file,
            frame_paths,
            self.ann_index,
            save_dir,
        )
        self._temporal_worker.progress.connect(self._on_temporal_progress)
        self._temporal_worker.finished.connect(self._on_temporal_done)
        self._temporal_worker.error.connect(self._on_temporal_error)
        self._temporal_worker.start()

    def _on_temporal_progress(self, done: int, total: int, frame_path: str):
        fname = os.path.basename(frame_path)
        self.statusBar().showMessage(f"SAM 2 propagating… {done}/{total}: {fname}")

    def _on_temporal_done(self, results: dict):
        n = len(results)
        self.statusBar().showMessage(f"SAM 2 propagation done: {n} frame(s) written.", 15000)

    def _on_temporal_error(self, msg: str):
        QMessageBox.critical(self, "SAM 2 Propagation Error", msg)
        self.statusBar().showMessage("SAM 2 propagation failed.", 8000)

    def _on_2d_error(self, msg: str):
        self.btnSegment2D.setEnabled(True)
        self.statusBar().showMessage(f"2D Segment error: {msg}", 15000)
        QMessageBox.critical(self, "2D Segment Error", msg)

    def semantic_segment(self):
        """3D LiDAR Segment：基于 2D 阶段产物做 CRF + 投影 + NAMF 融合。"""
        if not getattr(self, 'current_file', None):
            QMessageBox.warning(self, "No Image", "Please open an image first!")
            return
        try:
            self.ann_index.resolve_seg2d_raw(self.current_file)
        except Exception:
            QMessageBox.warning(self, "Missing 2D Result",
                                "请先点击 2D Segment 按钮生成 2D 分割结果。")
            return

        mode = self._ask_frame_mode("3D Segment Mode")
        if mode is None:
            return

        if mode == 'single':
            self.btnSemantic.setEnabled(False)
            self.statusBar().showMessage("3D Segment running...")
            pipeline = SemanticPipeline(self.config)
            self._sem_worker = _3DWorker(pipeline, self.current_file, self.ann_index)
            self._sem_image_path = self.current_file
            self._sem_worker.finished.connect(self._on_semantic_done)
            self._sem_worker.error.connect(self._on_semantic_error)
            self._sem_worker.start()
        else:
            self._multi3d_worker = _Multi3DWorker(
                self.config, self.current_file, self.ann_index
            )
            dlg = _MultiProgressDialog(self._multi3d_worker, "Multi-Frame 3D Segment", self)
            self._multi3d_worker.start()
            dlg.exec_()
            processed = dlg.get_result()
            if processed:
                QMessageBox.information(
                    self, "Multi-Frame 3D Segment",
                    f"Completed: {len(processed)} frame(s) projected to 3D."
                )
            self._refreshPointClouds()

    def _on_semantic_done(self, result: dict):
        self.btnSemantic.setEnabled(True)
        ply_path   = result.get("ply_path")
        seg3d_path = result.get("seg3d_path", "")
        fname = os.path.basename(self._sem_image_path)
        parts = [f"3D Segment done: {fname}"]
        if seg3d_path:
            parts.append(f"seg3d -> {os.path.basename(seg3d_path)}")
        if ply_path:
            parts.append(f"ply -> {os.path.basename(ply_path)}")
        self.statusBar().showMessage("  |  ".join(parts), 15000)
        for index in range(self.imageFileList.count()):
            item = self.imageFileList.item(index)
            if item.text() == fname:
                item.setForeground(QColor(169, 169, 169))
                break
        self._refreshPointClouds()

    def _on_semantic_error(self, msg: str):
        self.btnSemantic.setEnabled(True)
        self.statusBar().showMessage(f"3D Segment error: {msg}", 15000)
        QMessageBox.critical(self, "3D Segment Error", msg)

    # read_calib / select_points_in_frustum → 用 core.geometry 的实现


    # ===================== Visible Files / Dual PointCloud helpers =====================

    def _visibleSubdir(self, image_path: str):
        from pathlib import Path
        import re as _re
        visible_root = getattr(self.config, "visible", "")
        if not visible_root:
            raise ValueError("未配置 visible 目录。")
        p = Path(image_path).resolve()
        parts = list(p.parts)
        for i, name in enumerate(parts):
            if _re.fullmatch(r"image_\d+", name):
                if i == 0:
                    raise ValueError(f"image_k 之前没有 seq 目录：{image_path}")
                return Path(visible_root).resolve() / parts[i - 1] / name / p.stem
        raise ValueError(f"路径中未找到 image_k 目录：{image_path}")

    def _refreshVisibleFiles(self):
        self.visibleFileList.clear()
        if not getattr(self, "current_file", None):
            return
        try:
            sub = self._visibleSubdir(self.current_file)
        except ValueError:
            return
        if not sub.exists() or not sub.is_dir():
            return
        for entry in sorted(sub.iterdir()):
            if entry.is_file():
                item = QListWidgetItem(entry.name)
                item.setData(Qt.UserRole, str(entry))
                self.visibleFileList.addItem(item)

    def _onVisibleFileClicked(self, item):
        path = item.data(Qt.UserRole)
        if not path:
            return
        ext = os.path.splitext(path)[1].lower()
        if ext in (".png", ".jpg", ".jpeg", ".bmp"):
            try:
                self.loadImage(path, is_current_file=False)
            except Exception:
                import traceback; traceback.print_exc()

    def _color_xyz_with_seg3d(self, xyz, seg3d_path: str):
        labels = np.load(seg3d_path)
        cmap = getattr(self, "_label_colormap", None)
        N = xyz.shape[0]
        colors = np.full((N, 3), 200, dtype=np.uint8)
        if cmap is not None and len(cmap) > 0:
            ids = labels.astype(np.int64)
            ids = np.clip(ids, 0, len(cmap) - 1)
            colors = cmap[ids].astype(np.uint8)
            zero_mask = (labels == 0)
            colors[zero_mask] = (128, 128, 128)
        return colors

    def _image_to_velodyne_safe(self, image_path: str):
        try:
            return self.image_to_velodyne_path(image_path)
        except Exception:
            return None

    def _refreshPointClouds(self):
        # Fused
        try:
            self.fusedPCWidget.clearOverlayText()
        except Exception:
            pass
        ply_loaded = False
        if getattr(self, "current_file", None):
            try:
                ply_path = self.ann_index.resolve_ply3d(self.current_file)
                if ply_path and os.path.exists(ply_path):
                    ply_data = PlyData.read(ply_path)
                    fxyz = np.vstack([ply_data['vertex']['x'], ply_data['vertex']['y'], ply_data['vertex']['z']]).T
                    fcolors = np.vstack([ply_data['vertex']['red'], ply_data['vertex']['green'], ply_data['vertex']['blue']]).T
                    self.fusedPCWidget.plotPointCloud(fxyz, fcolors)
                    ply_loaded = True
            except FileNotFoundError:
                pass
            except Exception:
                import traceback; traceback.print_exc()
        if not ply_loaded:
            try:
                self.fusedPCWidget.closePointCloud()
            except Exception:
                pass
            self.fusedPCWidget.setVisible(True)
            try:
                self.fusedPCWidget.showOverlayText("None")
            except Exception:
                pass

        # Image
        try:
            self.imagePCWidget.clearOverlayText()
        except Exception:
            pass
        loaded_img_pc = False
        if getattr(self, "current_file", None):
            pcd_path = self._image_to_velodyne_safe(self.current_file)
            if pcd_path and os.path.exists(pcd_path):
                try:
                    point_cloud = np.fromfile(pcd_path, dtype=np.float32).reshape(-1, 4)
                    xyz = point_cloud[:, :3]
                    colors = None
                    try:
                        seg3d_path = self.ann_index.resolve_seg3d(self.current_file)
                        if seg3d_path and os.path.exists(seg3d_path):
                            colors = self._color_xyz_with_seg3d(xyz, seg3d_path)
                    except FileNotFoundError:
                        pass
                    except Exception:
                        import traceback; traceback.print_exc()
                    if colors is None:
                        colors = np.full((xyz.shape[0], 3), 255, dtype=np.uint8)
                    self.imagePCWidget.plotPointCloud(xyz, colors)
                    loaded_img_pc = True
                except Exception:
                    import traceback; traceback.print_exc()
        if not loaded_img_pc:
            try:
                self.imagePCWidget.closePointCloud()
            except Exception:
                pass
            self.imagePCWidget.setVisible(True)
            try:
                self.imagePCWidget.showOverlayText("None")
            except Exception:
                pass

    def _buildOverlayPixmap(self, filePath, is_current_file=True):
        """图层叠加：
        - 底层：散点合成 PNG（resolve_seg），若不存在则用原图
        - 顶层：seg2d_raw 的 .npy 类别图，按 LabelConfig 颜色表渲染，
          以 ``self.config.seg_overlay_alpha`` 半透明叠加（class_id==0 不叠加）
        """
        try:
            import cv2
            from PyQt5.QtGui import QImage

            raw_npy = None
            if is_current_file and getattr(self, "ann_index", None) is not None:
                try:
                    raw_npy = self.ann_index.resolve_seg2d_raw(filePath)
                except Exception:
                    raw_npy = None

            # 底层：始终用原图，分割结果以 α 半透明叠加
            base_bgr = cv2.imread(filePath)
            if base_bgr is None:
                return QPixmap(filePath)

            # 顶层：seg2d_raw 渲染并按 α 半透明叠加
            if raw_npy and os.path.isfile(raw_npy):
                class_map = np.load(raw_npy)
                if class_map.ndim == 3:
                    class_map = class_map[0] if class_map.shape[0] == 1 else class_map[..., 0]
                assert class_map.shape[:2] == base_bgr.shape[:2], (
                    f"Seg overlay shape {class_map.shape[:2]} does not match image {base_bgr.shape[:2]}: {raw_npy}"
                )
                cmap = getattr(self, "_label_colormap", None)
                if cmap is not None and len(cmap) > 0:
                    try:
                        alpha = float(self.config.get("seg_overlay_alpha", 0.5))
                    except Exception:
                        alpha = 0.5
                    alpha = max(0.0, min(1.0, alpha))

                    idx = np.clip(class_map.astype(np.int32), 0, len(cmap) - 1)
                    seg_bgr = cmap[idx][..., ::-1]                       # RGB -> BGR
                    mask = (class_map > 0)[..., None]
                    base_bgr = np.where(
                        mask,
                        (base_bgr.astype(np.float32) * (1.0 - alpha)
                         + seg_bgr.astype(np.float32) * alpha).astype(np.uint8),
                        base_bgr,
                    )

            rgb = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb.shape
            qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            return QPixmap.fromImage(qimg)
        except AssertionError:
            raise
        except Exception:
            import traceback; traceback.print_exc()
        return QPixmap(filePath)

    def enterRepairMode(self):
        if not getattr(self, "current_file", None):
            QMessageBox.warning(self, "No Image", "Please open an image first!")
            return
        try:
            raw_npy = self.ann_index.resolve_seg2d_raw(self.current_file)
        except Exception:
            raw_npy = None
        if not raw_npy or not os.path.isfile(raw_npy):
            QMessageBox.warning(
                self, "No Segmentation",
                "No segmentation .npy found for the current image.\n"
                "Run 'Tools → Image Segment' (or 2D Semantic) first."
            )
            return

        try:
            from .services.repair_session import RepairSession
            self._repair_session = RepairSession(raw_npy, self.current_file)
        except Exception as e:
            QMessageBox.critical(self, "Repair Error",
                                 f"Failed to open repair session:\n{e}")
            return

        if not hasattr(self, "_repair_toolbar") or self._repair_toolbar is None:
            from .ui.repair_toolbar import RepairToolbar
            icon_dir = os.path.join(os.path.dirname(__file__), "resource", "icon")
            self._repair_toolbar = RepairToolbar(icon_dir, self)
            self._repair_toolbar.commitRequested.connect(self._repairCommit)
            self._repair_toolbar.rollbackRequested.connect(self._repairRollback)
            self._repair_toolbar.exitRequested.connect(self.exitRepairMode)
            self._repair_toolbar.repairToolChanged.connect(self._onRepairToolChanged)
            self._repair_toolbar.selectToolChanged.connect(self._onRepairToolChanged)
            self._repair_toolbar.samSubModeChanged.connect(self._onSamSubModeChanged)
            self._repair_toolbar.applyRequested.connect(self._repair_apply_batch)
            self._repair_toolbar.visibilityChanged.connect(
                lambda vis: (
                    self._repairToolbarAction.blockSignals(True),
                    self._repairToolbarAction.setChecked(vis),
                    self._repairToolbarAction.blockSignals(False),
                )
            )
            self.addDockWidget(Qt.TopDockWidgetArea, self._repair_toolbar)
        self._repair_toolbar.clearChecks()
        self._repair_toolbar.show()
        self._repair_toolbar.setFloating(True)
        try:
            self._repairToolbarAction.blockSignals(True)
            self._repairToolbarAction.setChecked(True)
            self._repairToolbarAction.blockSignals(False)
        except Exception:
            pass

        # Hijack mouse events on image_label via eventFilter
        self._in_repair_mode = True
        self._repair_sam_submode = 'live'
        self.image_label.installEventFilter(self)
        self._repair_pending_selection = None  # ('rect'|'lasso', [(x,y), ...])
        self._repair_drawing = False
        self._build_repair_pixmap()
        self.statusBar().showMessage("Repair mode: ON", 3000)

    def exitRepairMode(self):
        if not getattr(self, "_in_repair_mode", False):
            return
        self._in_repair_mode = False
        try:
            self.image_label.removeEventFilter(self)
        except Exception:
            pass
        self._repair_session = None
        self._repair_pending_selection = None
        self._repair_drawing = False
        if hasattr(self, "_repair_toolbar") and self._repair_toolbar:
            self._repair_toolbar.hide()
        # Reload image normally so overlay reflects on-disk state
        if getattr(self, "current_file", None):
            try:
                self.loadImage(self.current_file)
            except Exception:
                pass
        self.statusBar().showMessage("Repair mode: OFF", 3000)

    def _toggle_repair_toolbar(self, on: bool):
        # Keep "toolbar visible" and "repair mode active" in sync, so that
        # re-opening the toolbar via the View menu after Exit also re-installs
        # the image_label event filter (otherwise selection tools won't work).
        if on:
            if not getattr(self, "_in_repair_mode", False):
                self.enterRepairMode()
            elif hasattr(self, "_repair_toolbar") and self._repair_toolbar is not None:
                self._repair_toolbar.show()
        else:
            if getattr(self, "_in_repair_mode", False):
                self.exitRepairMode()
            elif hasattr(self, "_repair_toolbar") and self._repair_toolbar is not None:
                self._repair_toolbar.hide()

    def _onRepairToolChanged(self, tool):
        # Switching tool ends the current SAM session (commits its result)
        s = getattr(self, "_repair_session", None)
        if s is not None:
            s.end_sam_session()
            s.clear_scatter_points()
        tb = getattr(self, "_repair_toolbar", None)
        # Reset batch sub-mode only when leaving SAM; keep submode if SAM is re-triggered
        if tool != 'sam':
            self._repair_sam_submode = 'live'
            if tb is not None:
                tb.btnSamBatch.blockSignals(True)
                tb.btnSamBatch.setChecked(False)
                tb.btnSamBatch.setText('○')
                tb.btnSamBatch.blockSignals(False)
                tb._updateApplyState()
        if tb is None:
            return
        # Cross-group exclusivity: picking a repair tool must release the
        # selection tool (otherwise the next mouse click on the image would
        # start drawing a new selection instead of triggering the repair op).
        if tool in ("lasso", "rect"):
            tb.uncheckRepairTools()
            return
        if tool in ("clear", "assign", "sam"):
            tb.uncheckSelectionTools()
        # Clear / Assign are immediate-action: execute as soon as the button
        # is picked, provided a selection has already been committed.
        if s is None or not s.has_selection():
            return
        if tool == "clear":
            s.apply_clear()
            self._build_repair_pixmap()
        elif tool == "assign":
            lid = self._current_label_id()
            if lid is None:
                self.statusBar().showMessage("Select a label first.", 3000)
                return
            s.apply_assign(lid)
            self._build_repair_pixmap()

    def _ensure_repair_sam(self):
        if getattr(self, "_repair_sam", None) is None:
            self.statusBar().showMessage("Loading SAM model...", 3000)
            QApplication.processEvents()
            self._repair_sam = SAMWrapper(self.config.sam_checkpoint)

    def _onSamSubModeChanged(self, mode: str):
        self._repair_sam_submode = mode
        s = getattr(self, "_repair_session", None)
        if s is None:
            return
        if mode == 'live':
            s.clear_scatter_points()
        else:  # batch
            s.end_sam_session()
            s.begin_sam_session()  # pre-capture baseline for re-entrant Apply
        self._build_repair_pixmap()

    def _repair_apply_batch(self):
        s = getattr(self, "_repair_session", None)
        if s is None or not s.has_scatter_points():
            self.statusBar().showMessage("No scatter points to apply.", 3000)
            return
        if not s.has_selection():
            self.statusBar().showMessage("Draw a selection first.", 3000)
            return
        try:
            self._ensure_repair_sam()
            self._repair_sam.set_image_cached(s.image_bgr, s.image_path)
            n = len(s.scatter_points)
            self.statusBar().showMessage(f"Running batch SAM on {n} scatter points…")
            QApplication.processEvents()
            s.apply_sam_batch(self._repair_sam)
            self._build_repair_pixmap()
            self.statusBar().showMessage(f"Batch SAM applied ({n} points).", 5000)
        except Exception as e:
            self.statusBar().showMessage(f"Batch SAM error: {e}", 5000)

    def _current_label_id(self):
        name = getattr(self, "active_label", None)
        if not name:
            return None
        m = getattr(self, "_label_name_to_id", None) or {}
        return m.get(name)

    def _label_id_to_color(self, label_id: int) -> 'QColor':
        cmap = getattr(self, "_label_colormap", None)
        if cmap is not None and 0 <= label_id < len(cmap):
            r, g, b = int(cmap[label_id][0]), int(cmap[label_id][1]), int(cmap[label_id][2])
            return QColor(r, g, b)
        return QColor(128, 128, 128)

    def _repairCommit(self):
        s = getattr(self, "_repair_session", None)
        if s is None:
            return
        try:
            path = s.commit()

            # 同步刷新 label_2D 目录里的可视化 PNG（与 SemanticPipeline.run_2d 保持一致）
            try:
                self._refresh_label2d_png_from_raw(path, s.image_path)
            except Exception as _vis_err:
                import traceback; traceback.print_exc()
                self.statusBar().showMessage(
                    f"Repair committed, but label_2D PNG refresh failed: {_vis_err}", 8000
                )
            else:
                self.statusBar().showMessage(
                    f"Repair committed: {os.path.basename(path)} (.bak + label_2D PNG updated)", 5000
                )

            self._build_repair_pixmap()
        except Exception as e:
            QMessageBox.critical(self, "Commit Error", str(e))

    def _refresh_label2d_png_from_raw(self, raw_npy_path: str, image_path: str):
        """读 seg2d_raw .npy，重新生成 label_2D/<stem>.png 并 upsert_seg 到索引。

        与 SemanticPipeline.run_2d() 里 point2cam_label 的分支等价，
        保证 Repair 修改后 label_2D 目录的静态 PNG 与最新 raw 对齐。
        """
        import cv2, os
        import numpy as np
        from .core.config import LabelConfig

        save_dir = getattr(self.config, "label_2D", None)
        if not save_dir:
            raise RuntimeError("label_2D 目录未配置")
        os.makedirs(save_dir, exist_ok=True)

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"无法读取图像：{image_path}")

        class_map = np.load(raw_npy_path).astype(np.uint8)
        if class_map.ndim == 3:
            class_map = class_map[0] if class_map.shape[0] == 1 else class_map[..., 0]

        seg_name = self.ann_index.default_seg_name(image_path, ext=".png")
        img_vis = os.path.join(save_dir, seg_name)

        label_cfg = LabelConfig(self.config.label_config)
        image_t = np.transpose(image, (2, 0, 1))
        merged_hwc = class_map[..., None]  # [H, W, 1]
        point2cam_label(merged_hwc, image_t, img_vis, label_cfg)

        try:
            self.ann_index.upsert_seg(image_path, img_vis)
        except Exception:
            import traceback; traceback.print_exc()

    def _repairRollback(self):
        s = getattr(self, "_repair_session", None)
        if s is None:
            return
        s.rollback()
        self._build_repair_pixmap()
        self.statusBar().showMessage("Repair rolled back to original", 3000)

    # ------------------------------------------------------------------
    # Coordinate transform & rendering
    # ------------------------------------------------------------------
    def _screen_to_image(self, pos):
        """QLabel-local mouse pos -> original image (int x, int y) or None."""
        label_size = self.image_label.size()
        pixmap = self.image_label.pixmap()
        if pixmap is None or getattr(self, "original_pixmap", None) is None:
            return None
        pixmap_size = pixmap.size()
        x_off = max(0, (label_size.width() - pixmap_size.width()) / 2)
        y_off = max(0, (label_size.height() - pixmap_size.height()) / 2)
        x_in = pos.x() - x_off
        y_in = pos.y() - y_off
        if (x_in < 0 or y_in < 0 or
                x_in >= pixmap_size.width() or y_in >= pixmap_size.height()):
            return None
        sx = pixmap_size.width() / self.original_pixmap.width()
        sy = pixmap_size.height() / self.original_pixmap.height()
        return int(x_in / sx), int(y_in / sy)

    def _build_repair_pixmap(self):
        """Render image + working_label overlay + selection + SAM points."""
        import cv2
        from PyQt5.QtGui import QImage
        s = self._repair_session
        if s is None:
            return
        base_bgr = s.image_bgr.copy()
        cmap = getattr(self, "_label_colormap", None)
        if cmap is not None and len(cmap) > 0:
            try:
                alpha = float(self.config.get("seg_overlay_alpha", 0.5))
            except Exception:
                alpha = 0.5
            alpha = max(0.0, min(1.0, alpha))
            label = s.working_label
            idx = np.clip(label.astype(np.int32), 0, len(cmap) - 1)
            seg_bgr = cmap[idx][..., ::-1]
            m = (label > 0)[..., None]
            base_bgr = np.where(
                m,
                (base_bgr.astype(np.float32) * (1.0 - alpha)
                 + seg_bgr.astype(np.float32) * alpha).astype(np.uint8),
                base_bgr,
            )
        rgb = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.original_pixmap = QPixmap.fromImage(qimg)
        scaled = self.original_pixmap.scaled(
            self.original_pixmap.size() * self.scale_factor,
            Qt.KeepAspectRatio, Qt.SmoothTransformation,
        )
        # Overlay: pending selection / committed selection outline / SAM points
        painter = QPainter(scaled)
        try:
            sf = self.scale_factor
            # Pending (drawing in-progress)
            pend = getattr(self, "_repair_pending_selection", None)
            if pend is not None:
                kind, pts = pend
                pen = QPen(QColor(255, 220, 0)); pen.setWidth(2); pen.setStyle(Qt.DashLine)
                painter.setPen(pen); painter.setBrush(Qt.NoBrush)
                if kind == 'rect' and len(pts) == 2:
                    from PyQt5.QtCore import QRect
                    p1 = QPoint(int(pts[0][0]*sf), int(pts[0][1]*sf))
                    p2 = QPoint(int(pts[1][0]*sf), int(pts[1][1]*sf))
                    painter.drawRect(QRect(p1, p2).normalized())
                elif kind == 'lasso' and len(pts) >= 2:
                    qpts = [QPoint(int(x*sf), int(y*sf)) for (x, y) in pts]
                    for i in range(len(qpts)-1):
                        painter.drawLine(qpts[i], qpts[i+1])
            elif s.has_selection():
                pen = QPen(QColor(255, 220, 0)); pen.setWidth(2); pen.setStyle(Qt.DashLine)
                painter.setPen(pen); painter.setBrush(Qt.NoBrush)
                mask_u8 = (s.selection_mask.astype(np.uint8) * 255)
                contours, _ = cv2.findContours(
                    mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                for cnt in contours:
                    qpts = [
                        QPoint(int(p[0][0]*sf), int(p[0][1]*sf)) for p in cnt
                    ]
                    if len(qpts) < 2:
                        continue
                    for i in range(len(qpts)):
                        painter.drawLine(qpts[i], qpts[(i+1) % len(qpts)])
            # SAM tmp points — branch on Live vs Batch mode
            if getattr(self, '_repair_sam_submode', 'live') == 'batch':
                # Batch: scatter points coloured by label
                _white = QColor(255, 255, 255)
                for (sx, sy, slid) in getattr(s, 'scatter_points', []):
                    cx, cy = int(sx * sf), int(sy * sf)
                    sc = self._label_id_to_color(slid)
                    painter.setBrush(sc)
                    painter.setPen(QPen(_white, 1))
                    painter.drawEllipse(QPoint(cx, cy), 6, 6)
            else:
                # Live: 正样本: 当前标签色实心圆; 负样本: 红色空心 + ✕
                _pos_color = self.labels.get(
                    getattr(self, "active_label", None), QColor(0, 255, 0)
                )
                _neg_color = QColor(255, 0, 0)
                _sam_labels = getattr(s, "sam_labels", [1] * len(s.sam_points))
                for (x, y), lab in zip(s.sam_points, _sam_labels):
                    cx, cy = int(x * sf), int(y * sf)
                    if lab:
                        painter.setBrush(_pos_color)
                        painter.setPen(QPen(_pos_color.darker(150), 2))
                        painter.drawEllipse(QPoint(cx, cy), 5, 5)
                    else:
                        painter.setBrush(Qt.NoBrush)
                        painter.setPen(QPen(_neg_color, 2))
                        painter.drawEllipse(QPoint(cx, cy), 5, 5)
                        painter.drawLine(cx - 4, cy - 4, cx + 4, cy + 4)
                        painter.drawLine(cx - 4, cy + 4, cx + 4, cy - 4)
        finally:
            painter.end()
        self.image_label.setPixmap(scaled)

    # ------------------------------------------------------------------
    # Mouse handlers (called from eventFilter)
    # ------------------------------------------------------------------
    def _repair_mouse_press(self, event):
        # SAM-assisted 修复模式下，右键 = 负样本点；其他工具仍只接受左键
        rep_tool_pre = self._repair_toolbar.currentRepairTool()
        if event.button() == Qt.RightButton:
            if rep_tool_pre != 'sam':
                return
        elif event.button() != Qt.LeftButton:
            return
        pos = self._screen_to_image(event.pos())
        if pos is None:
            return
        x, y = pos
        sel_tool = self._repair_toolbar.currentSelectTool()
        rep_tool = rep_tool_pre
        s = self._repair_session

        # Selection drawing takes priority when a selection tool is active
        if sel_tool in ('lasso', 'rect'):
            self._repair_drawing = True
            if sel_tool == 'rect':
                self._repair_pending_selection = ('rect', [(x, y), (x, y)])
            else:
                self._repair_pending_selection = ('lasso', [(x, y)])
            self._build_repair_pixmap()
            return

        if rep_tool == 'clear':
            if not s.has_selection():
                self.statusBar().showMessage("Draw a selection first.", 3000); return
            s.apply_clear()
            self._build_repair_pixmap()
            return

        if rep_tool == 'assign':
            lid = self._current_label_id()
            if lid is None:
                self.statusBar().showMessage("Select a label first.", 3000); return
            if not s.has_selection():
                self.statusBar().showMessage("Draw a selection first.", 3000); return
            s.apply_assign(lid)
            self._build_repair_pixmap()
            return

        if rep_tool == 'sam':
            lid = self._current_label_id()
            if lid is None:
                self.statusBar().showMessage("Select a label first.", 3000); return
            if not s.has_selection():
                self.statusBar().showMessage("Draw a selection first.", 3000); return

            if getattr(self, '_repair_sam_submode', 'live') == 'batch':
                # Batch mode: accumulate scatter points, no immediate SAM call
                hit_idx = -1
                hit_r2 = 8 * 8
                for i, (px, py, _) in enumerate(s.scatter_points):
                    if (px - x) * (px - x) + (py - y) * (py - y) <= hit_r2:
                        hit_idx = i
                        break
                if hit_idx >= 0:
                    s.scatter_points.pop(hit_idx)
                else:
                    s.scatter_points.append((int(x), int(y), int(lid)))
                self._build_repair_pixmap()
                return

            # Live mode: original real-time SAM logic
            try:
                self._ensure_repair_sam()
                if s.sam_baseline is None:
                    s.begin_sam_session()

                pt_label = 1 if event.button() == Qt.LeftButton else 0

                # 命中已有提示点 → 取消该点（正/负点统一阈值），否则新增
                hit_idx = -1
                hit_r2 = 8 * 8  # 8 px 命中半径
                for i, (px, py) in enumerate(s.sam_points):
                    if (px - x) * (px - x) + (py - y) * (py - y) <= hit_r2:
                        hit_idx = i
                        break
                if hit_idx >= 0:
                    s.sam_points.pop(hit_idx)
                    s.sam_labels.pop(hit_idx)
                else:
                    s.add_sam_point(x, y, pt_label)

                if not s.sam_points:
                    # 没有提示点了：恢复到 baseline，不调用 SAM
                    s.working_label = s.sam_baseline.copy()
                    self._build_repair_pixmap()
                    return

                if sum(s.sam_labels) == 0:
                    # 仅有负样本点：跳过预测，恢复 baseline 并提示
                    s.working_label = s.sam_baseline.copy()
                    self.statusBar().showMessage(
                        "需要至少一个正样本点（左键）", 3000,
                    )
                    self._build_repair_pixmap()
                    return

                self._repair_sam.set_image_cached(s.image_bgr, s.image_path)
                mask = self._repair_sam.predict_with_points(
                    s.sam_points, list(s.sam_labels)
                )
                s.apply_sam_mask(mask, lid)
                self._build_repair_pixmap()
            except Exception as e:
                self.statusBar().showMessage(f"SAM error: {e}", 5000)
            return

    def _repair_mouse_move(self, event):
        if not getattr(self, "_repair_drawing", False):
            return
        pos = self._screen_to_image(event.pos())
        if pos is None:
            return
        kind, pts = self._repair_pending_selection
        if kind == 'rect':
            self._repair_pending_selection = ('rect', [pts[0], pos])
        else:  # lasso
            pts.append(pos)
        self._build_repair_pixmap()

    def _repair_mouse_release(self, event):
        if not getattr(self, "_repair_drawing", False):
            return
        if event.button() != Qt.LeftButton:
            return
        self._repair_drawing = False
        kind, pts = self._repair_pending_selection
        self._repair_pending_selection = None
        s = self._repair_session
        H, W = s.H, s.W
        mask = np.zeros((H, W), dtype=bool)
        if kind == 'rect' and len(pts) == 2:
            x1, y1 = pts[0]; x2, y2 = pts[1]
            x1, x2 = sorted((max(0, min(W, x1)), max(0, min(W, x2))))
            y1, y2 = sorted((max(0, min(H, y1)), max(0, min(H, y2))))
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = True
        elif kind == 'lasso' and len(pts) >= 3:
            import cv2
            poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            m = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(m, [poly], 255)
            mask = m.astype(bool)
        s.set_selection(mask if mask.any() else None)
        self._build_repair_pixmap()
