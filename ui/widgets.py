# scatterlabel/ui/widgets.py
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFrame, QGraphicsView, QGraphicsScene
from PyQt5.QtGui import QFont, QColor, QVector3D
from PyQt5.QtCore import Qt, QPoint, QPropertyAnimation, QTimer, QFile
from PyQt5.QtWidgets import QGraphicsDropShadowEffect, QApplication
import numpy as np
import pyqtgraph.opengl as gl

class PointCloudWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        self.label = QLabel("Point Cloud Viewer")
        self.label.setFont(QFont("Arial", 12))
        btnClose = QPushButton("Close")
        btnClose.setFixedWidth(60)
        btnClose.clicked.connect(self.closePointCloud)
        header.addWidget(self.label)
        header.addStretch()
        header.addWidget(btnClose)
        self._layout.addLayout(header)
        self.glView = None
        self._scatter = None
        self._last_xyz = None
        self._last_colors = None
        self._replot_pending = False
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.timeout.connect(self._on_resize_settled)
        self._buildGlView()

    def _buildGlView(self):
        self.glView = gl.GLViewWidget()
        self.glView.setBackgroundColor(0, 0, 0)
        self._layout.addWidget(self.glView)
        self._overlayLabel = QLabel("", self.glView)
        self._overlayLabel.setAlignment(Qt.AlignCenter)
        self._overlayLabel.setStyleSheet(
            "color: #ddd; background: transparent;"
            " font: bold 24px 'Arial';"
        )
        self._overlayLabel.hide()
        self.glView.installEventFilter(self)

    def rebuildGlView(self):
        old_view = self.glView
        if old_view is not None:
            try:
                old_view.hide()
            except Exception:
                pass
            self._layout.removeWidget(old_view)
            old_view.setParent(None)
            old_view.deleteLater()

        # GLScatterPlotItem caches shader program in a class variable.
        # Reset it when context may change (dock float/re-dock), otherwise
        # OpenGL can try to reuse an invalid program id in the new context.
        try:
            gl.GLScatterPlotItem._shaderProgram = None
        except Exception:
            pass

        self.glView = None
        self._scatter = None
        self._buildGlView()

    def plotPointCloud(self, xyz, colors=None):
        self._last_xyz = xyz
        self._last_colors = colors
        self.clearOverlayText()
        if self._scatter is not None:
            self.glView.removeItem(self._scatter)
            self._scatter = None
        if colors is not None:
            colors = np.asarray(colors, dtype=np.float64)
            if colors.max() > 1.0:
                colors = colors / 255.0
            alpha = np.ones((len(colors), 1), dtype=np.float64)
            rgba = np.hstack([colors, alpha])
        else:
            rgba = (0.5, 0.5, 0.5, 1.0)
        self._scatter = gl.GLScatterPlotItem(
            pos=np.asarray(xyz, dtype=np.float64),
            color=rgba,
            size=2,
            pxMode=True,
        )
        self.glView.addItem(self._scatter)
        center = xyz.mean(axis=0)
        dist = np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0))
        self.glView.setCameraPosition(
            pos=QVector3D(center[0], center[1], center[2]),
            distance=dist * 0.8,
        )

    def replot(self):
        if self._last_xyz is None:
            return
        if self._replot_pending:
            return
        self._replot_pending = True
        try:
            if not self.isVisible():
                self.setVisible(True)
            self.plotPointCloud(self._last_xyz, self._last_colors)
        finally:
            self._replot_pending = False

    def closePointCloud(self):
        if self._scatter is not None:
            self.glView.removeItem(self._scatter)
            self._scatter = None
        self._last_xyz = None
        self._last_colors = None
        self._replot_pending = False
        self.setVisible(False)

    def showOverlayText(self, text: str):
        ov = getattr(self, "_overlayLabel", None)
        if ov is None:
            return
        ov.setText(text)
        ov.resize(self.glView.size())
        ov.move(0, 0)
        ov.raise_()
        ov.show()

    def clearOverlayText(self):
        ov = getattr(self, "_overlayLabel", None)
        if ov is not None:
            ov.hide()
            ov.setText("")

    def eventFilter(self, obj, ev):
        from PyQt5.QtCore import QEvent
        if obj is self.glView and ev.type() == QEvent.Resize:
            # suppress paintGL during continuous resize; re-enable after drag settles
            self.glView.setUpdatesEnabled(False)
            self._resize_timer.start(100)
            ov = getattr(self, "_overlayLabel", None)
            if ov is not None and ov.isVisible():
                ov.resize(self.glView.size())
                ov.move(0, 0)
        return super().eventFilter(obj, ev)

    def _on_resize_settled(self):
        self.glView.setUpdatesEnabled(True)
        self.glView.update()



class ImageSegWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._label = QLabel("No image segment result")
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setFont(QFont("Arial", 12))
        self._label.setStyleSheet("color: #888;")
        layout.addWidget(self._label)
        self._has_image = False

    def showImage(self, path):
        from PyQt5.QtGui import QPixmap
        pix = QPixmap(path)
        if pix.isNull():
            self.clear()
            return
        scaled = pix.scaled(self._label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._label.setPixmap(scaled)
        self._label.setStyleSheet("")
        self._has_image = True

    def clear(self):
        self._label.clear()
        self._label.setText("No image segment result")
        self._label.setStyleSheet("color: #888;")
        self._has_image = False


class ToolTip(QFrame):

    def __init__(self, text='', parent=None):
        super().__init__(parent=parent)
        self.__text = text
        self.__duration = 1000
        self.timer = QTimer(self)
        self.hBox = QHBoxLayout(self)
        self.label = QLabel(text, self)
        self.ani = QPropertyAnimation(self, b'windowOpacity', self)

        # set layout
        self.hBox.addWidget(self.label)
        self.hBox.setContentsMargins(10, 7, 10, 7)

        # add shadow
        self.shadowEffect = QGraphicsDropShadowEffect(self)
        self.shadowEffect.setBlurRadius(32)
        self.shadowEffect.setColor(QColor(0, 0, 0, 60))
        self.shadowEffect.setOffset(0, 5)
        self.setGraphicsEffect(self.shadowEffect)

        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.hide)

        # set style
        self.setAttribute(Qt.WA_StyledBackground)
        self.setDarkTheme(False)
        self.__setQss()

    def text(self):
        return self.__text

    def setText(self, text: str):
        """ set text on tooltip """
        self.__text = text
        self.label.setText(text)
        self.label.adjustSize()
        self.adjustSize()

    def duration(self):
        return self.__duration

    def setDuration(self, duration: int):
        """ set tooltip duration in milliseconds """
        self.__duration = abs(duration)

    def __setQss(self):
        """ set style sheet """
        f = QFile("resource/tooltip.qss")
        f.open(QFile.ReadOnly)
        self.setStyleSheet(str(f.readAll(), encoding='utf-8'))
        f.close()

        self.label.adjustSize()
        self.adjustSize()

    def setDarkTheme(self, dark=False):
        """ set dark theme """
        dark = 'true' if dark else 'false'
        self.setProperty('dark', dark)
        self.label.setProperty('dark', dark)
        self.setStyle(QApplication.style())

    def showEvent(self, e):
        self.timer.stop()
        self.timer.start(self.__duration)
        super().showEvent(e)

    def hideEvent(self, e):
        self.timer.stop()
        super().hideEvent(e)

class _ImageView(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        _scene = QGraphicsScene(self)
        self.setScene(_scene)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setStyleSheet("background-color: white;")
