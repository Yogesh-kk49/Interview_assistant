# Copyright (c) 2026 YK Product. All rights reserved.
"""PySide6 overlay widget for LocalCoach."""
import logging
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSizeGrip,
    QPushButton, QScrollArea,
)
from PySide6.QtCore import (
    Qt, QPoint, QTimer, Signal, Slot, QRect,
)
from PySide6.QtGui import (
    QColor, QPainter, QPen, QBrush, QMouseEvent,
)

from localcoach.ui.styles import OVERLAY_STYLE

logger = logging.getLogger(__name__)


class OverlayWidget(QWidget):
    """Frameless, translucent, always-on-top overlay for interview answers.

    Features:
    - Draggable by clicking anywhere on the widget
    - Edge-resizable
    - Adjustable opacity and font size
    - Collapsible to a small pill (status dot + one line)
    - Recording dot indicator
    - Click-through mode with visible border
    - Remembers position and size
    """

    # Signals
    position_changed = Signal(int, int)
    size_changed = Signal(int, int)
    opacity_changed = Signal(float)
    close_requested = Signal()
    quit_requested = Signal()
    settings_requested = Signal()

    RESIZE_MARGIN = 6  # pixels from edge for resize cursor
    MIN_WIDTH = 200
    MIN_HEIGHT = 60
    PILL_HEIGHT = 36

    def __init__(self, parent=None):
        super().__init__(parent)

        # State
        self._recording = False
        self._recording_dot_visible = False
        self._collapsed = False
        self._click_through = False
        self._visible = True
        self._dragging = False
        self._resizing = False
        self._resize_edge = None
        self._drag_start = QPoint()
        self._drag_start_geo = QRect()
        self._opacity = 0.96
        self._font_size = 14
        self._expanded_height = 300
        self._hide_from_screen_share = True

        # Window flags: frameless, always on top, tool window
        self.setWindowFlags(
            Qt.FramelessWindowHint |
            Qt.WindowStaysOnTopHint |
            Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setObjectName("overlay")
        self.setMinimumSize(self.MIN_WIDTH, self.MIN_HEIGHT)

        # Default geometry
        self.setGeometry(100, 100, 420, 300)

        self._setup_ui()
        self._apply_opacity()

        # Blink timer for recording dot
        self._blink_timer = QTimer(self)
        self._blink_timer.timeout.connect(self._blink_recording_dot)
        self._blink_timer.setInterval(500)

    def _setup_ui(self):
        """Set up the overlay layout."""
        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(8, 6, 8, 6)
        self._main_layout.setSpacing(4)

        # Top bar: recording dot + status
        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)

        self._recording_dot = QLabel("●")
        self._recording_dot.setObjectName("recording_dot")
        self._recording_dot.setFixedWidth(20)
        self._recording_dot.setAlignment(Qt.AlignCenter)
        self._recording_dot.hide()
        top_bar.addWidget(self._recording_dot)

        self._status_label = QLabel("Ready")
        self._status_label.setObjectName("status_label")
        top_bar.addWidget(self._status_label, 1)

        self._latency_label = QLabel("")
        self._latency_label.setObjectName("latency_label")
        self._latency_label.setAlignment(Qt.AlignRight)
        top_bar.addWidget(self._latency_label)

        self._settings_btn = QPushButton("⚙")
        self._settings_btn.setObjectName("settings_btn")
        self._settings_btn.setFixedSize(26, 22)
        self._settings_btn.setToolTip("Open Settings (Upload Resume & Project Codebase)")
        self._settings_btn.clicked.connect(self.settings_requested.emit)
        top_bar.addWidget(self._settings_btn)

        self._collapse_btn = QPushButton("▼")
        self._collapse_btn.setObjectName("collapse_btn")
        self._collapse_btn.setFixedSize(22, 22)
        self._collapse_btn.setToolTip("Collapse to pill (or double-click anywhere)")
        self._collapse_btn.clicked.connect(self.toggle_collapsed)
        top_bar.addWidget(self._collapse_btn)

        self._close_btn = QPushButton("✕")
        self._close_btn.setObjectName("close_btn")
        self._close_btn.setFixedSize(22, 22)
        self._close_btn.setToolTip("Quit LocalCoach")
        self._close_btn.clicked.connect(self._on_close_clicked)
        top_bar.addWidget(self._close_btn)

        self._main_layout.addLayout(top_bar)

        # Question label
        self._question_label = QLabel("")
        self._question_label.setObjectName("question_label")
        self._question_label.setWordWrap(True)
        self._question_label.setMaximumHeight(48)
        self._main_layout.addWidget(self._question_label)

        # Scroll area for answer
        self._scroll_area = QScrollArea(self)
        self._scroll_area.setObjectName("scroll_area")
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QScrollArea.NoFrame)
        self._scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        scroll_content = QWidget()
        scroll_content.setObjectName("scroll_content")
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(0, 0, 0, 0)
        scroll_layout.setSpacing(0)

        # Answer label (main content)
        self._answer_label = QLabel("")
        self._answer_label.setObjectName("answer_label")
        self._answer_label.setWordWrap(True)
        self._answer_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._answer_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        scroll_layout.addWidget(self._answer_label)
        scroll_layout.addStretch(1)

        self._scroll_area.setWidget(scroll_content)
        self._main_layout.addWidget(self._scroll_area, 1)

        # Size grip
        self._size_grip = QSizeGrip(self)
        self._size_grip.setFixedSize(12, 12)

        self.setStyleSheet(OVERLAY_STYLE)

    def _apply_opacity(self):
        """Apply window opacity — handled via paintEvent alpha only for correct compositing."""
        # We do NOT use setWindowOpacity() because it multiplies with the paint alpha,
        # causing double-transparency. Instead, opacity is baked into the background
        # alpha in paintEvent(). Keep window opacity at 1.0 always.
        self.setWindowOpacity(1.0)

    # --- Public API ---

    @Slot(str)
    def set_question(self, text: str):
        """Set the question text."""
        self._question_label.setText(f"❓ {text}" if text else "")
        if self._collapsed and text:
            self._status_label.setText(text[:60] + "..." if len(text) > 60 else text)

    @Slot(str)
    def set_answer(self, text: str):
        """Set the full answer text."""
        self._answer_label.setText(text)
        if hasattr(self, "_scroll_area"):
            self._scroll_area.verticalScrollBar().setValue(0)

    @Slot(str)
    def append_answer(self, token: str):
        """Append a token to the current answer (streaming)."""
        current = self._answer_label.text()
        self._answer_label.setText(current + token)
        if hasattr(self, "_scroll_area"):
            vbar = self._scroll_area.verticalScrollBar()
            if vbar.maximum() - vbar.value() <= 60:
                vbar.setValue(vbar.maximum())

    @Slot()
    def clear_answer(self):
        """Clear the answer display."""
        self._answer_label.setText("")
        self._question_label.setText("")
        if hasattr(self, "_scroll_area"):
            self._scroll_area.verticalScrollBar().setValue(0)

    @Slot(str)
    def set_status(self, text: str):
        """Set the status line."""
        self._status_label.setText(text)

    @Slot(str)
    def set_latency(self, text: str):
        """Set the latency display."""
        self._latency_label.setText(text)

    @Slot(bool)
    def set_recording(self, active: bool):
        """Set recording state. Shows/hides recording dot."""
        self._recording = active
        self._recording_dot_visible = active
        if active:
            self._recording_dot.show()
            self._recording_dot.setText("●")
            self._blink_timer.start()
        else:
            self._recording_dot.hide()
            self._blink_timer.stop()

    def set_opacity(self, opacity: float):
        """Set overlay opacity (0.1 to 1.0).

        Opacity is baked into the paint background alpha — setWindowOpacity is
        kept at 1.0 to avoid double-transparency with compositing.
        """
        self._opacity = max(0.1, min(1.0, float(opacity)))
        self.update()  # Trigger paintEvent to redraw with new alpha
        self.opacity_changed.emit(self._opacity)

    def set_font_size(self, size: int):
        """Set answer font size in pixels."""
        self._font_size = max(8, min(48, int(size)))
        font = self._answer_label.font()
        font.setPixelSize(self._font_size)
        self._answer_label.setFont(font)
        self._answer_label.setStyleSheet(
            f"QLabel#answer_label {{ "
            f"font-size: {self._font_size}px; "
            f"color: #F8FAFC; "
            f"padding: 6px 8px; line-height: 1.5; "
            f"}}"
        )
        self.update()

    def apply_settings(self, settings: dict):
        """Apply geometry and visual settings dynamically."""
        if 'overlay_opacity' in settings:
            self.set_opacity(settings['overlay_opacity'])
        if 'overlay_font_size' in settings:
            self.set_font_size(settings['overlay_font_size'])
        if 'hide_from_screen_share' in settings:
            self.set_screen_share_hidden(settings['hide_from_screen_share'])

    def set_screen_share_hidden(self, enabled: bool):
        """Enable or disable hiding this window from screen capture."""
        self._hide_from_screen_share = bool(enabled)
        self._apply_screen_capture_protection()

    def _apply_screen_capture_protection(self):
        """Exclude overlay from screen shares, screenshots, and recording tools (Windows 10/11).

        Uses SetWindowDisplayAffinity with WDA_EXCLUDEFROMCAPTURE (0x00000011).
        The window remains 100% visible and interactive to the user on their screen,
        but is completely omitted from screen sharing in Zoom, Google Meet, Teams,
        Discord, and screenshots.
        """
        import sys
        if sys.platform != "win32":
            return

        try:
            import ctypes
            hwnd = int(self.winId())
            if getattr(self, "_hide_from_screen_share", True):
                # WDA_EXCLUDEFROMCAPTURE = 0x00000011 (Windows 10 2004+ and Windows 11)
                WDA_EXCLUDEFROMCAPTURE = 0x00000011
                res = ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
                if not res:
                    # Fallback to WDA_MONITOR (0x00000001) for older builds
                    ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, 0x00000001)
                logger.debug("Applied WDA_EXCLUDEFROMCAPTURE to HWND %s (hide_from_screen_share=True)", hwnd)
            else:
                WDA_NONE = 0x00000000
                ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_NONE)
                logger.debug("Cleared display affinity on HWND %s (hide_from_screen_share=False)", hwnd)
        except Exception as e:
            logger.debug("Failed to set window display affinity: %s", e)

    def showEvent(self, event):
        """Re-apply screen capture exclusion whenever window is shown or recreated."""
        super().showEvent(event)
        self._apply_screen_capture_protection()

    def toggle_collapsed(self):
        """Toggle between full and pill/collapsed mode."""
        self._collapsed = not self._collapsed
        if self._collapsed:
            self._collapse_btn.setText("▲")
            self._collapse_btn.setToolTip("Expand overlay")
            self._expanded_height = self.height()
            self._question_label.hide()
            if hasattr(self, "_scroll_area"):
                self._scroll_area.hide()
            else:
                self._answer_label.hide()
            self._latency_label.hide()
            self.setFixedHeight(self.PILL_HEIGHT)
        else:
            self._collapse_btn.setText("▼")
            self._collapse_btn.setToolTip("Collapse to pill")
            self._question_label.show()
            if hasattr(self, "_scroll_area"):
                self._scroll_area.show()
            else:
                self._answer_label.show()
            self._latency_label.show()
            self.setMinimumHeight(self.MIN_HEIGHT)
            self.setMaximumHeight(16777215)
            self.resize(self.width(), self._expanded_height)

    def _on_close_clicked(self):
        """Handle close button click: request full application quit."""
        self.quit_requested.emit()

    def set_click_through(self, enabled: bool):
        """Enable/disable click-through mode."""
        self._click_through = enabled
        if enabled:
            self.setWindowFlags(
                self.windowFlags() | Qt.WindowTransparentForInput
            )
            self.setObjectName("overlay_clickthrough")
        else:
            self.setWindowFlags(
                self.windowFlags() & ~Qt.WindowTransparentForInput
            )
            self.setObjectName("overlay")

        self.setStyleSheet(OVERLAY_STYLE)
        self.show()  # Need to show() after changing window flags

    def restore_geometry_from_config(self, config):
        """Restore position and size from config."""
        x = getattr(config, 'overlay_x', None)
        y = getattr(config, 'overlay_y', None)
        w = getattr(config, 'overlay_width', None)
        h = getattr(config, 'overlay_height', None)
        opacity = getattr(config, 'overlay_opacity', None)
        font_size = getattr(config, 'overlay_font_size', None)

        try:
            if x is not None and y is not None:
                self.move(x, y)
            if w is not None and h is not None:
                self.resize(w, h)
            if opacity is not None:
                self.set_opacity(opacity)
            if font_size is not None:
                self.set_font_size(font_size)
        except RuntimeError:
            pass

        self._hide_from_screen_share = getattr(config, 'hide_from_screen_share', True)
        self._apply_screen_capture_protection()

    def save_geometry_to_config(self, config):
        """Save position and size to config."""
        try:
            geo = self.geometry()
            config.overlay_x = geo.x()
            config.overlay_y = geo.y()
            config.overlay_width = geo.width()
            config.overlay_height = geo.height()
        except RuntimeError:
            pass

        config.overlay_opacity = getattr(self, "_opacity", 0.96)
        config.overlay_font_size = getattr(self, "_font_size", 14)
        config.hide_from_screen_share = getattr(self, "_hide_from_screen_share", True)

    def show_notice(self, text: str, duration_ms: int = 3000):
        """Show a temporary notice in the status bar."""
        self._status_label.setText(text)
        QTimer.singleShot(duration_ms, lambda: self._status_label.setText("Ready"))

    # --- Private methods ---

    def _blink_recording_dot(self):
        """Blink the recording dot."""
        if self._recording_dot_visible:
            current = self._recording_dot.text()
            self._recording_dot.setText("" if current == "●" else "●")

    def _get_resize_edge(self, pos: QPoint) -> str | None:
        """Determine which edge the mouse is near for resizing."""
        rect = self.rect()
        m = self.RESIZE_MARGIN

        edges = []
        if pos.x() <= m:
            edges.append("left")
        elif pos.x() >= rect.width() - m:
            edges.append("right")
        if pos.y() <= m:
            edges.append("top")
        elif pos.y() >= rect.height() - m:
            edges.append("bottom")

        return "+".join(edges) if edges else None

    def _update_cursor_for_edge(self, edge: str | None):
        """Update cursor shape for resize edge."""
        if edge is None:
            self.setCursor(Qt.ArrowCursor)
        elif edge in ("left", "right"):
            self.setCursor(Qt.SizeHorCursor)
        elif edge in ("top", "bottom"):
            self.setCursor(Qt.SizeVerCursor)
        elif edge in ("top+left", "bottom+right"):
            self.setCursor(Qt.SizeFDiagCursor)
        elif edge in ("top+right", "bottom+left"):
            self.setCursor(Qt.SizeBDiagCursor)
        else:
            self.setCursor(Qt.SizeAllCursor)

    # --- Event handlers ---

    def paintEvent(self, event):
        """Custom paint for translucent background.

        Opacity is applied only here (not via setWindowOpacity) to avoid
        double-transparency on compositing window managers.
        Full opacity (1.0) → alpha 252 (nearly opaque dark panel).
        Lower opacity values scale the alpha down proportionally.
        """
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Background: deep dark navy, alpha scales with user-chosen opacity
        # alpha=252 at opacity=1.0 gives a nearly solid dark panel
        alpha = int(252 * self._opacity)
        bg_color = QColor(10, 12, 22, alpha)
        painter.setBrush(QBrush(bg_color))

        # Border
        if self._click_through:
            painter.setPen(QPen(QColor(255, 165, 0, 220), 2))
        else:
            border_alpha = int(200 * self._opacity)
            painter.setPen(QPen(QColor(56, 68, 85, border_alpha), 1))

        painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 8, 8)
        painter.end()

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton:
            edge = self._get_resize_edge(event.position().toPoint())
            if edge:
                self._resizing = True
                self._resize_edge = edge
                self._drag_start = event.globalPosition().toPoint()
                self._drag_start_geo = self.geometry()
            else:
                self._dragging = True
                self._drag_start = event.globalPosition().toPoint() - self.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        if self._dragging:
            self.move(event.globalPosition().toPoint() - self._drag_start)
        elif self._resizing:
            self._handle_resize(event.globalPosition().toPoint())
        else:
            edge = self._get_resize_edge(event.position().toPoint())
            self._update_cursor_for_edge(edge)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton:
            self._dragging = False
            self._resizing = False
            self._resize_edge = None
            self.position_changed.emit(self.x(), self.y())
            self.size_changed.emit(self.width(), self.height())
        super().mouseReleaseEvent(event)

    def _handle_resize(self, global_pos: QPoint):
        """Handle resize based on which edge is being dragged."""
        geo = QRect(self._drag_start_geo)
        delta = global_pos - self._drag_start

        if "right" in self._resize_edge:
            geo.setWidth(max(self.MIN_WIDTH, self._drag_start_geo.width() + delta.x()))
        if "bottom" in self._resize_edge:
            geo.setHeight(max(self.MIN_HEIGHT, self._drag_start_geo.height() + delta.y()))
        if "left" in self._resize_edge:
            new_width = max(self.MIN_WIDTH, self._drag_start_geo.width() - delta.x())
            geo.setLeft(self._drag_start_geo.right() - new_width)
        if "top" in self._resize_edge:
            new_height = max(self.MIN_HEIGHT, self._drag_start_geo.height() - delta.y())
            geo.setTop(self._drag_start_geo.bottom() - new_height)

        self.setGeometry(geo)

    def mouseDoubleClickEvent(self, event: QMouseEvent):
        """Double-click to toggle collapsed mode."""
        if event.button() == Qt.LeftButton:
            self.toggle_collapsed()
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event):
        """Scroll the answer text on mouse wheel.

        If Ctrl is held, optionally adjusts opacity.
        """
        # Power user shortcut: Ctrl + Mouse Wheel adjusts opacity
        if event.modifiers() & Qt.ControlModifier:
            delta = event.angleDelta().y()
            if delta > 0:
                self.set_opacity(self._opacity + 0.05)
            else:
                self.set_opacity(self._opacity - 0.05)
            event.accept()
            return

        # Normal mouse wheel: scroll the answer area
        if hasattr(self, "_scroll_area") and self._scroll_area.isVisible():
            vbar = self._scroll_area.verticalScrollBar()
            delta = event.angleDelta().y()
            step = 36  # Smooth scroll step
            if delta > 0:
                vbar.setValue(vbar.value() - step)
            else:
                vbar.setValue(vbar.value() + step)
            event.accept()
        else:
            super().wheelEvent(event)
