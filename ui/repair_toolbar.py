# -*- coding: utf-8 -*-
"""Floating repair toolbar.

Layout (left to right):
    [Lasso | Rect]  ‖  [Clear | Assign | SAM]  ‖  [Commit | Rollback | Exit]

Title bar has Minimize (collapse body) and Close (hide self) buttons.
"""
import os
from PyQt5.QtWidgets import (
    QDockWidget, QWidget, QHBoxLayout, QToolButton, QButtonGroup,
    QFrame, QLabel, QPushButton,
)
from PyQt5.QtCore import Qt, pyqtSignal, QSize
from PyQt5.QtGui import QIcon


class RepairToolbar(QDockWidget):
    selectToolChanged = pyqtSignal(str)   # 'lasso' | 'rect'
    repairToolChanged = pyqtSignal(str)   # 'clear' | 'assign' | 'sam'
    samSubModeChanged = pyqtSignal(str)   # 'live' | 'batch'
    applyRequested = pyqtSignal()
    commitRequested = pyqtSignal()
    rollbackRequested = pyqtSignal()
    exitRequested = pyqtSignal()

    def __init__(self, icon_dir: str, parent=None):
        super().__init__("Repair Mask", parent)
        self.icon_dir = icon_dir
        self.setObjectName("RepairToolbarDock")
        self.setFeatures(
            QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
            | QDockWidget.DockWidgetClosable
        )
        # Pure floating panel: don't allow re-docking, otherwise the main
        # window keeps recomputing dock drop targets during drag, which
        # repaints the central image widget on every mouse move (flicker).
        self.setAllowedAreas(Qt.NoDockWidgetArea)

        # Tooltips on a floating dock widget only appear automatically when the
        # window is the active window; force them to always show.
        self.setAttribute(Qt.WA_AlwaysShowToolTips, True)

        self._body = QWidget()
        self._body_visible = True
        self._buildBody()
        self.setWidget(self._body)
        self._buildTitleBar()
        # Shrink to fit content; otherwise QDockWidget defaults to a wide size.
        self.adjustSize()

    # ------------------------------------------------------------------
    def eventFilter(self, obj, ev):
        # Show ClosedHand cursor while dragging the title bar.
        if obj is getattr(self, "_titleBar", None):
            t = ev.type()
            from PyQt5.QtCore import QEvent
            if t == QEvent.MouseButtonPress:
                obj.setCursor(Qt.ClosedHandCursor)
            elif t == QEvent.MouseButtonRelease:
                obj.setCursor(Qt.OpenHandCursor)
        return super().eventFilter(obj, ev)

    def showEvent(self, ev):
        super().showEvent(ev)
        # Ensure final size matches sizeHint (QDockWidget sometimes inflates).
        self.resize(self.sizeHint())

    # ------------------------------------------------------------------
    def _buildTitleBar(self):
        bar = QWidget()
        bar.setCursor(Qt.OpenHandCursor)
        bar.installEventFilter(self)
        self._titleBar = bar
        h = QHBoxLayout(bar)
        h.setContentsMargins(6, 2, 6, 2)
        h.setSpacing(4)
        title = QLabel("Repair Mask")
        title.setStyleSheet("font-weight:bold;")
        title.setCursor(Qt.OpenHandCursor)
        h.addWidget(title)
        h.addStretch()

        self._btnMin = QToolButton()
        self._btnMin.setCursor(Qt.ArrowCursor)
        self._btnMin.setText("\u2014")
        self._btnMin.setToolTip("Minimize / restore")
        self._btnMin.setAutoRaise(True)
        self._btnMin.clicked.connect(self._toggleMinimize)
        h.addWidget(self._btnMin)

        btnClose = QToolButton()
        btnClose.setCursor(Qt.ArrowCursor)
        btnClose.setText("\u2715")
        btnClose.setToolTip("Close (View -> Repair Toolbar to reopen)")
        btnClose.setAutoRaise(True)
        btnClose.clicked.connect(self.close)
        h.addWidget(btnClose)
        self.setTitleBarWidget(bar)

    def _toggleMinimize(self):
        self._body_visible = not self._body_visible
        self._body.setVisible(self._body_visible)
        self._btnMin.setText("\u2014" if self._body_visible else "\u25a2")

    # ------------------------------------------------------------------
    _BTN_SIZE = QSize(32, 32)
    _ICON_SIZE = QSize(24, 24)

    def _mkBtn(self, icon_name, tip):
        b = QToolButton()
        path = os.path.join(self.icon_dir, icon_name)
        if os.path.exists(path):
            b.setIcon(QIcon(path))
            b.setIconSize(self._ICON_SIZE)
        else:
            b.setText(tip[:4])
        b.setToolTip(tip)
        b.setCheckable(True)
        b.setAutoRaise(True)
        b.setFixedSize(self._BTN_SIZE)
        return b

    def _mkActionBtn(self, icon_name, fallback_text, tip):
        b = QToolButton()
        path = os.path.join(self.icon_dir, icon_name)
        if os.path.exists(path):
            b.setIcon(QIcon(path))
            b.setIconSize(self._ICON_SIZE)
        else:
            b.setText(fallback_text)
        b.setToolTip(tip)
        b.setAutoRaise(True)
        b.setFixedSize(self._BTN_SIZE)
        return b

    def _sep(self):
        f = QFrame()
        f.setFrameShape(QFrame.VLine)
        f.setFrameShadow(QFrame.Sunken)
        f.setFixedWidth(2)
        f.setContentsMargins(0, 4, 0, 4)
        return f

    def _buildBody(self):
        h = QHBoxLayout(self._body)
        h.setContentsMargins(4, 2, 4, 2)
        h.setSpacing(1)

        # ----- Selection tools -----
        self.btnLasso = self._mkBtn('lasso.png', 'Lasso select')
        self.btnRect = self._mkBtn('rectangle.png', 'Rectangle select')
        self._selGroup = QButtonGroup(self)
        self._selGroup.setExclusive(True)
        self._selGroup.addButton(self.btnLasso)
        self._selGroup.addButton(self.btnRect)
        self.btnLasso.toggled.connect(
            lambda on: on and self.selectToolChanged.emit('lasso')
        )
        self.btnRect.toggled.connect(
            lambda on: on and self.selectToolChanged.emit('rect')
        )
        h.addWidget(self.btnLasso)
        h.addWidget(self.btnRect)
        h.addWidget(self._sep())

        # ----- Repair tools -----
        self.btnClear = self._mkBtn('clear.png', 'Clear (set selection to 0)')
        self.btnAssign = self._mkBtn('dye.png', 'Assign current label to selection')
        self.btnSam = self._mkBtn(
            'meta.png',
            'SAM-assisted refine: click positive points inside selection',
        )
        # Live/Batch sub-mode toggle — sits right of btnSam, not in _repGroup
        self.btnSamBatch = QToolButton()
        self.btnSamBatch.setCheckable(True)
        self.btnSamBatch.setText('○')
        self.btnSamBatch.setToolTip('Batch mode: place scatter points, then Apply')
        self.btnSamBatch.setAutoRaise(True)
        self.btnSamBatch.setFixedSize(QSize(20, 32))
        self._repGroup = QButtonGroup(self)
        self._repGroup.setExclusive(True)
        self._repGroup.addButton(self.btnClear)
        self._repGroup.addButton(self.btnAssign)
        self._repGroup.addButton(self.btnSam)
        self.btnClear.toggled.connect(
            lambda on: on and self.repairToolChanged.emit('clear')
        )
        self.btnAssign.toggled.connect(
            lambda on: on and self.repairToolChanged.emit('assign')
        )
        self.btnSam.toggled.connect(
            lambda on: on and self.repairToolChanged.emit('sam')
        )
        self.btnSam.toggled.connect(self._updateApplyState)
        # clicked fires only on user interaction; toggled also fires on programmatic setChecked
        self.btnSamBatch.clicked.connect(
            lambda on: self.samSubModeChanged.emit('batch' if on else 'live')
        )
        self.btnSamBatch.clicked.connect(
            lambda on: self.btnSamBatch.setText('●' if on else '○')
        )
        self.btnSamBatch.toggled.connect(self._updateApplyState)
        h.addWidget(self.btnClear)
        h.addWidget(self.btnAssign)
        h.addWidget(self.btnSam)
        h.addWidget(self.btnSamBatch)
        h.addWidget(self._sep())
        # Apply button (batch SAM execute) — disabled until batch mode active
        self.btnApply = self._mkActionBtn(
            'commit.png', '▶', 'Apply SAM to scatter points (Batch mode)'
        )
        self.btnApply.setEnabled(False)
        self.btnApply.clicked.connect(self.applyRequested.emit)
        h.addWidget(self.btnApply)
        h.addWidget(self._sep())

        # ----- Commit / Rollback / Exit -----
        self.btnCommit = self._mkActionBtn(
            'Save.png', 'Save', 'Save edits to .npy (backup as .npy.bak)'
        )
        self.btnCommit.clicked.connect(self.commitRequested.emit)
        self.btnRollback = self._mkActionBtn(
            'rollback.png', 'Rollback', 'Discard all edits since entering repair mode'
        )
        self.btnRollback.clicked.connect(self.rollbackRequested.emit)
        self.btnExit = self._mkActionBtn(
            'exit.png', 'Exit', 'Exit repair mode'
        )
        self.btnExit.clicked.connect(self.exitRequested.emit)
        h.addWidget(self.btnCommit)
        h.addWidget(self.btnRollback)
        h.addWidget(self.btnExit)
        h.addStretch(1)
        # Tightly fit content so the floating dock doesn't stretch full width.
        from PyQt5.QtWidgets import QSizePolicy
        self._body.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Maximum)

    # ------------------------------------------------------------------
    def currentSelectTool(self) -> str:
        if self.btnLasso.isChecked():
            return 'lasso'
        if self.btnRect.isChecked():
            return 'rect'
        return ''

    def currentRepairTool(self) -> str:
        if self.btnClear.isChecked():
            return 'clear'
        if self.btnAssign.isChecked():
            return 'assign'
        if self.btnSam.isChecked():
            return 'sam'
        return ''

    def _updateApplyState(self):
        enabled = self.btnSam.isChecked() and self.btnSamBatch.isChecked()
        self.btnApply.setEnabled(enabled)

    def clearChecks(self):
        self._selGroup.setExclusive(False)
        self._repGroup.setExclusive(False)
        for b in (self.btnLasso, self.btnRect,
                  self.btnClear, self.btnAssign, self.btnSam):
            b.setChecked(False)
        self._selGroup.setExclusive(True)
        self._repGroup.setExclusive(True)
        self.btnSamBatch.blockSignals(True)
        self.btnSamBatch.setChecked(False)
        self.btnSamBatch.setText('○')
        self.btnSamBatch.blockSignals(False)
        self._updateApplyState()

    def _uncheck_group(self, group):
        # QButtonGroup with exclusive=True refuses programmatic uncheck;
        # toggle exclusivity off, uncheck, then restore.
        group.setExclusive(False)
        for b in group.buttons():
            if b.isChecked():
                b.blockSignals(True)
                b.setChecked(False)
                b.blockSignals(False)
        group.setExclusive(True)

    def uncheckSelectionTools(self):
        self._uncheck_group(self._selGroup)

    def uncheckRepairTools(self):
        self._uncheck_group(self._repGroup)
