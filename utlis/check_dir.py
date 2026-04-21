# utils/path_utils.py
import os
from PyQt5.QtWidgets import QMessageBox, QWidget, QApplication

def _qwidget_parent(parent) -> QWidget:
    """尽力把 parent 变成 QWidget；不行就返回当前激活窗口或 None。"""
    if isinstance(parent, QWidget):
        return parent
    # 常见：自定义类里有 main_window / window / parent() 指向 QWidget
    cand = getattr(parent, "main_window", None) or getattr(parent, "window", None)
    if isinstance(cand, QWidget):
        return cand
    try:
        cand = parent.parent()
        if isinstance(cand, QWidget):
            return cand
    except Exception:
        pass
    return QApplication.activeWindow()  # 可能为 None

def ensure_dir_exists(path: str, desc: str = "目标目录", parent=None):
    """
    检查并创建目录。失败时弹窗并返回 None；成功返回规范化路径字符串。
    """
    path = (path or "").strip()
    qparent = _qwidget_parent(parent)

    if not path:
        QMessageBox.warning(qparent, f"{desc} 错误", f"未设置 {desc}，请在 [设置] 中指定有效文件夹。")
        return None

    try:
        os.makedirs(path, exist_ok=True)
    except Exception as e:
        QMessageBox.warning(qparent, f"{desc} 错误", f"无法创建 {desc}：\n{path}\n\n{e}")
        return None

    return os.path.normpath(path)
