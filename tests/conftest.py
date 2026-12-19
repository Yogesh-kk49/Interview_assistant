"""Pytest configuration and fixtures for LocalCoach."""
import sys
import types
from unittest.mock import MagicMock

# If PySide6 is not installed, install mock objects so headless/unit tests can run
try:
    import PySide6
except ImportError:
    class DummySignal:
        def __init__(self, *args, **kwargs):
            self._callbacks = []

        def connect(self, cb):
            self._callbacks.append(cb)

        def emit(self, *args, **kwargs):
            for cb in self._callbacks:
                try:
                    cb(*args, **kwargs)
                except Exception:
                    pass

    def Signal(*args, **kwargs):
        return DummySignal()

    def Slot(*args, **kwargs):
        def decorator(f):
            return f
        return decorator

    class DummyQt:
        FramelessWindowHint = 0x00000800
        WindowStaysOnTopHint = 0x00040000
        Tool = 0x00000004
        WA_TranslucentBackground = 120
        AlignCenter = 0x0084
        AlignRight = 0x0002
        AlignTop = 0x0020
        AlignLeft = 0x0001
        TextSelectableByMouse = 0x0001
        WindowTransparentForInput = 0x00080000
        Checked = MagicMock()
        Checked.value = 2
        Unchecked = MagicMock()
        Unchecked.value = 0
        Horizontal = 1
        Vertical = 2
        WindowContextHelpButtonHint = 0x00010000
        ArrowCursor = 0
        SizeHorCursor = 1
        SizeVerCursor = 2
        SizeFDiagCursor = 3
        SizeBDiagCursor = 4
        SizeAllCursor = 5
        LeftButton = 1
        RightButton = 2
        PlainText = 0

    class DummyRect:
        def __init__(self, x=0, y=0, w=100, h=100):
            self._x, self._y, self._w, self._h = x, y, w, h
        def x(self): return self._x
        def y(self): return self._y
        def width(self): return self._w
        def height(self): return self._h
        def setWidth(self, w): self._w = w
        def setHeight(self, h): self._h = h
        def left(self): return self._x
        def right(self): return self._x + self._w
        def top(self): return self._y
        def bottom(self): return self._y + self._h
        def setLeft(self, l): self._x = l
        def setTop(self, t): self._y = t
        def adjusted(self, *a): return self

    class DummyPoint:
        def __init__(self, x=0, y=0):
            self._x, self._y = x, y
        def x(self): return self._x
        def y(self): return self._y
        def __sub__(self, other):
            return DummyPoint(self._x - other.x(), self._y - other.y())
        def __add__(self, other):
            return DummyPoint(self._x + other.x(), self._y + other.y())

    class DummyWidget:
        def __init__(self, *args, **kwargs):
            self._signals = {}
        def setWindowFlags(self, *a, **k): pass
        def setAttribute(self, *a, **k): pass
        def setObjectName(self, *a, **k): pass
        def setMinimumSize(self, *a, **k): pass
        def setGeometry(self, *a, **k): pass
        def setStyleSheet(self, *a, **k): pass
        def setWindowOpacity(self, *a, **k): pass
        def show(self): pass
        def hide(self): pass
        def close(self): pass
        def resize(self, *a, **k): pass
        def move(self, *a, **k): pass
        def rect(self): return DummyRect(0, 0, 420, 300)
        def windowFlags(self): return 0
        def isVisible(self): return True
        def height(self): return 300
        def width(self): return 420
        def pos(self): return DummyPoint(100, 100)
        def geometry(self): return DummyRect(100, 100, 420, 300)
        def setFixedHeight(self, *a): pass
        def setMinimumHeight(self, *a): pass
        def setMaximumHeight(self, *a): pass
        def setCursor(self, *a): pass
        def text(self): return ""
        def setText(self, *a): pass
        def addWidget(self, *a, **k): pass
        def addLayout(self, *a, **k): pass
        def addStretch(self, *a, **k): pass
        def setContentsMargins(self, *a): pass
        def setSpacing(self, *a): pass
        def setFixedWidth(self, *a): pass
        def setAlignment(self, *a): pass
        def setWordWrap(self, *a): pass
        def setTextInteractionFlags(self, *a): pass

    class DummyTimer:
        def __init__(self, *args, **kwargs):
            self.timeout = DummySignal()
        def setInterval(self, *a): pass
        def start(self, *a): pass
        def stop(self): pass
        @staticmethod
        def singleShot(ms, cb): pass

    pyside6 = types.ModuleType("PySide6")
    qtwidgets = types.ModuleType("PySide6.QtWidgets")
    qtcore = types.ModuleType("PySide6.QtCore")
    qtgui = types.ModuleType("PySide6.QtGui")

    # QtCore
    qtcore.Qt = DummyQt
    qtcore.QPoint = DummyPoint
    qtcore.QSize = MagicMock
    qtcore.QRect = DummyRect
    qtcore.QTimer = DummyTimer
    qtcore.Signal = Signal
    qtcore.Slot = Slot
    qtcore.QObject = DummyWidget

    class DummySystemTrayIcon(DummyWidget):
        Information = 1
        MessageIcon = MagicMock()
        MessageIcon.Information = 1
        ActivationReason = MagicMock()
        ActivationReason.DoubleClick = 2

    # QtWidgets
    qtwidgets.QWidget = DummyWidget
    qtwidgets.QDialog = DummyWidget
    qtwidgets.QVBoxLayout = DummyWidget
    qtwidgets.QHBoxLayout = DummyWidget
    qtwidgets.QLabel = DummyWidget
    qtwidgets.QSizeGrip = DummyWidget
    qtwidgets.QApplication = MagicMock
    qtwidgets.QSystemTrayIcon = DummySystemTrayIcon
    qtwidgets.QMenu = DummyWidget
    qtwidgets.QPushButton = DummyWidget
    qtwidgets.QComboBox = DummyWidget
    qtwidgets.QSlider = DummyWidget
    qtwidgets.QSpinBox = DummyWidget
    qtwidgets.QDoubleSpinBox = DummyWidget
    qtwidgets.QCheckBox = DummyWidget
    qtwidgets.QLineEdit = DummyWidget
    qtwidgets.QGroupBox = DummyWidget
    qtwidgets.QTabWidget = DummyWidget
    qtwidgets.QFileDialog = MagicMock
    qtwidgets.QFormLayout = DummyWidget
    qtwidgets.QTextEdit = DummyWidget
    qtwidgets.QMessageBox = MagicMock
    qtwidgets.QTableWidget = DummyWidget
    qtwidgets.QTableWidgetItem = MagicMock
    qtwidgets.QHeaderView = MagicMock
    qtwidgets.QSplitter = DummyWidget

    # QtGui
    qtgui.QFont = MagicMock
    qtgui.QColor = MagicMock
    qtgui.QPainter = MagicMock
    qtgui.QPen = MagicMock
    qtgui.QBrush = MagicMock
    qtgui.QCursor = MagicMock
    qtgui.QMouseEvent = MagicMock
    qtgui.QResizeEvent = MagicMock
    qtgui.QMoveEvent = MagicMock
    qtgui.QIcon = MagicMock
    qtgui.QPixmap = MagicMock
    qtgui.QAction = MagicMock

    pyside6.QtWidgets = qtwidgets
    pyside6.QtCore = qtcore
    pyside6.QtGui = qtgui

    sys.modules["PySide6"] = pyside6
    sys.modules["PySide6.QtWidgets"] = qtwidgets
    sys.modules["PySide6.QtCore"] = qtcore
    sys.modules["PySide6.QtGui"] = qtgui
