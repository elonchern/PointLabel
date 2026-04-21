# scatterlabel/ui/layouts.py
from PyQt5.QtWidgets import QLayout
from PyQt5.QtCore import Qt, QRect, QSize, QPoint

class FlowLayout(QLayout):
    def __init__(self, parent=None, margin=0, spacing=10):
        super().__init__(parent)
        if parent is not None:
            self.setContentsMargins(margin, margin, margin, margin)
        self.setSpacing(spacing)
        self.itemList = []

    def addItem(self, item):
        self.itemList.append(item)

    def count(self):
        return len(self.itemList)

    def itemAt(self, index):
        return self.itemList[index] if 0 <= index < len(self.itemList) else None

    def takeAt(self, index):
        if 0 <= index < len(self.itemList):
            return self.itemList.pop(index)
        return None

    def expandingDirections(self):
        return Qt.Orientations(Qt.Orientation(0))

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self.doLayout(QRect(0, 0, width, 0), True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self.doLayout(rect, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for item in self.itemList:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left()+margins.right(), margins.top()+margins.bottom())
        return size

    def doLayout(self, rect, testOnly):
        spaceY = self.spacing()
        y = rect.y()
        lines, current_line, current_width = [], [], 0
        spaceX = self.spacing()

        for item in self.itemList:
            item_width = item.sizeHint().width()
            if current_line and (current_width + spaceX + item_width > rect.width()):
                lines.append(current_line)
                current_line, current_width = [], 0
            if current_line:
                current_width += spaceX
            current_width += item_width
            current_line.append(item)
        if current_line:
            lines.append(current_line)

        col_x_positions = []
        first_line = lines[0] if lines else []
        total_item_width = sum(i.sizeHint().width() for i in first_line)
        count = len(first_line)
        spacing = (rect.width() - total_item_width) // (count - 1) if count > 1 else 0

        x = rect.x()
        for item in first_line:
            col_x_positions.append(x)
            x += item.sizeHint().width() + spacing

        for line_items in lines:
            max_height = 0
            for idx, item in enumerate(line_items):
                item_size = item.sizeHint()
                x = col_x_positions[idx] if idx < len(col_x_positions) else col_x_positions[-1] + (item_size.width()+spaceX)*(idx-len(col_x_positions)+1)
                if not testOnly:
                    item.setGeometry(QRect(QPoint(x, y), item_size))
                max_height = max(max_height, item_size.height())
            y += max_height + spaceY
        return y - rect.y()