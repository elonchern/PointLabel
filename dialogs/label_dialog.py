# scatterlabel/dialogs/label_dialog.py
from PyQt5.QtWidgets import QDialog, QVBoxLayout, QFormLayout, QHBoxLayout, QPushButton, QDialogButtonBox, QLineEdit, QColorDialog
from PyQt5.QtGui import QColor
from ..core.config import LabelConfig

class LabelDialog(QDialog):
    def __init__(self, parent=None, config=None):
        super().__init__(parent)
        self.setWindowTitle("Select Labels")
        self.layout = QVBoxLayout(self)
        self.form_layout = QFormLayout(); self.entries = []

        label_map = LabelConfig(config.label_config)
        for item in label_map.get_labels():
            name = item["name"]; r,g,b = item.get("color", [128,128,128])
            self._add_entry(name, QColor(r,g,b))

        add_btn = QPushButton("Add Custom Label"); add_btn.clicked.connect(lambda: self._add_entry(""))
        self.layout.addLayout(self.form_layout); self.layout.addWidget(add_btn)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject)
        self.layout.addWidget(buttons)

    def _add_entry(self, label_text="", color=QColor("gray")):
        row = QHBoxLayout(); le = QLineEdit(label_text)
        btn_color = QPushButton("Color"); btn_color.color = color
        btn_color.setStyleSheet(f"background-color:{color.name()}; color:white")
        btn_color.clicked.connect(lambda: self._pick_color(btn_color))
        btn_delete = QPushButton("Delete")
        def _del():
            le.deleteLater(); btn_color.deleteLater(); btn_delete.deleteLater();
            self.form_layout.removeRow(le); self.entries[:] = [e for e in self.entries if e[0] is not le]
        btn_delete.clicked.connect(_del)
        row.addWidget(btn_color); row.addWidget(btn_delete)
        self.form_layout.addRow(le, row); self.entries.append((le, btn_color))

    def _pick_color(self, btn):
        c = QColorDialog.getColor(btn.color)
        if c.isValid(): btn.color = c; btn.setStyleSheet(f"background-color:{c.name()}; color:white")

    def getLabels(self):
        out = {}
        for le, btn in self.entries:
            name = le.text().strip()
            if name: out[name] = btn.color
        return out