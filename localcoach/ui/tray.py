# Copyright (c) 2026 YK Product. All rights reserved.
"""System tray icon and menu for LocalCoach."""
import logging
from PySide6.QtWidgets import QSystemTrayIcon, QMenu
from PySide6.QtGui import QIcon, QPixmap, QPainter, QColor, QAction
from PySide6.QtCore import Signal, Slot

logger = logging.getLogger(__name__)


def _create_icon(color: str = "gray", size: int = 64) -> QIcon:
    """Create a simple colored circle icon."""
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(0, 0, 0, 0))

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)

    if color == "red":
        painter.setBrush(QColor(255, 50, 50))
        painter.setPen(QColor(200, 30, 30))
    elif color == "green":
        painter.setBrush(QColor(50, 200, 50))
        painter.setPen(QColor(30, 150, 30))
    else:
        painter.setBrush(QColor(120, 120, 140))
        painter.setPen(QColor(80, 80, 100))

    margin = size // 8
    painter.drawEllipse(margin, margin, size - 2 * margin, size - 2 * margin)

    # Draw "LC" text
    painter.setPen(QColor(255, 255, 255))
    font = painter.font()
    font.setPixelSize(size // 3)
    font.setBold(True)
    painter.setFont(font)
    painter.drawText(pixmap.rect(), 0x0084, "LC")  # AlignCenter

    painter.end()
    return QIcon(pixmap)


class SystemTray(QSystemTrayIcon):
    """System tray icon with menu for LocalCoach.

    Shows a red icon while recording, gray when idle.
    """

    # Signals
    toggle_listening_requested = Signal()
    show_overlay_requested = Signal()
    hide_overlay_requested = Signal()
    settings_requested = Signal()
    history_requested = Signal()
    quit_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)

        self._recording = False
        self._overlay_visible = True

        # Icons
        self._icon_idle = _create_icon("gray")
        self._icon_recording = _create_icon("red")
        self._icon_ready = _create_icon("green")

        self.setIcon(self._icon_idle)
        self.setToolTip("LocalCoach - Interview Practice Assistant")

        self._setup_menu()

        # Double-click to toggle overlay
        self.activated.connect(self._on_activated)

    def _setup_menu(self):
        """Create the tray context menu."""
        self._menu = QMenu()

        # Start/Pause listening
        self._listen_action = QAction("▶ Start Listening", self._menu)
        self._listen_action.triggered.connect(self.toggle_listening_requested.emit)
        self._menu.addAction(self._listen_action)

        self._menu.addSeparator()

        # Show/Hide overlay
        self._overlay_action = QAction("👁 Hide Overlay", self._menu)
        self._overlay_action.triggered.connect(self._toggle_overlay)
        self._menu.addAction(self._overlay_action)

        self._menu.addSeparator()

        # Settings
        settings_action = QAction("⚙ Settings", self._menu)
        settings_action.triggered.connect(self.settings_requested.emit)
        self._menu.addAction(settings_action)

        # Session History
        history_action = QAction("📋 Session History", self._menu)
        history_action.triggered.connect(self.history_requested.emit)
        self._menu.addAction(history_action)

        self._menu.addSeparator()

        # Quit
        quit_action = QAction("✖ Quit", self._menu)
        quit_action.triggered.connect(self.quit_requested.emit)
        self._menu.addAction(quit_action)

        self.setContextMenu(self._menu)

    def _on_activated(self, reason):
        """Handle tray icon activation."""
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._toggle_overlay()

    def _toggle_overlay(self):
        """Toggle overlay visibility."""
        if self._overlay_visible:
            self.hide_overlay_requested.emit()
            self._overlay_action.setText("👁 Show Overlay")
            self._overlay_visible = False
        else:
            self.show_overlay_requested.emit()
            self._overlay_action.setText("👁 Hide Overlay")
            self._overlay_visible = True

    @Slot(bool)
    def set_recording(self, active: bool):
        """Update tray icon to reflect recording state.

        The tray icon MUST be red while capturing. This cannot be disabled.
        """
        self._recording = active
        if active:
            self.setIcon(self._icon_recording)
            self.setToolTip("LocalCoach - 🔴 Recording")
            self._listen_action.setText("⏸ Pause Listening")
        else:
            self.setIcon(self._icon_ready)
            self.setToolTip("LocalCoach - Ready")
            self._listen_action.setText("▶ Start Listening")

    def set_overlay_visible(self, visible: bool):
        """Update menu text to match overlay state."""
        self._overlay_visible = visible
        if visible:
            self._overlay_action.setText("👁 Hide Overlay")
        else:
            self._overlay_action.setText("👁 Show Overlay")

    def show_message(self, title: str, message: str,
                     icon: QSystemTrayIcon.MessageIcon = QSystemTrayIcon.Information,
                     duration_ms: int = 3000):
        """Show a balloon notification."""
        self.showMessage(title, message, icon, duration_ms)
