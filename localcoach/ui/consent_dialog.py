# Copyright (c) 2026 YK Product. All rights reserved.
"""First-run consent dialog."""
import logging
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QPushButton, QHBoxLayout, QCheckBox,
)
from PySide6.QtCore import Qt

from localcoach.ui.styles import CONSENT_STYLE
from localcoach.constants import CONSENT_TEXT

logger = logging.getLogger(__name__)


class ConsentDialog(QDialog):
    """First-run consent notice shown before the app starts."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("LocalCoach - Welcome")
        self.setFixedSize(520, 440)
        self.setStyleSheet(CONSENT_STYLE)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)

        self._accepted = False
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(16)
        layout.setContentsMargins(24, 24, 24, 24)

        # Title
        title = QLabel("🎓 LocalCoach")
        title.setObjectName("title_label")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        subtitle = QLabel("Local Interview Practice Assistant")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("color: #a6adc8; font-size: 13px;")
        layout.addWidget(subtitle)

        # Consent text
        consent_label = QLabel(CONSENT_TEXT)
        consent_label.setObjectName("consent_text")
        consent_label.setWordWrap(True)
        consent_label.setTextFormat(Qt.PlainText)
        layout.addWidget(consent_label)

        # Acknowledgment checkbox
        self._ack_checkbox = QCheckBox(
            "I understand and will only use this where AI assistance is explicitly permitted"
        )
        self._ack_checkbox.stateChanged.connect(self._on_ack_changed)
        layout.addWidget(self._ack_checkbox)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        self._decline_btn = QPushButton("Decline && Exit")
        self._decline_btn.clicked.connect(self.reject)
        btn_layout.addWidget(self._decline_btn)

        self._accept_btn = QPushButton("I Agree")
        self._accept_btn.setObjectName("accept_button")
        self._accept_btn.setEnabled(False)
        self._accept_btn.clicked.connect(self._on_accept)
        btn_layout.addWidget(self._accept_btn)

        layout.addLayout(btn_layout)

    def _on_ack_changed(self, state):
        self._accept_btn.setEnabled(state == Qt.Checked.value)

    def _on_accept(self):
        self._accepted = True
        self.accept()

    @property
    def was_accepted(self) -> bool:
        return self._accepted

    @staticmethod
    def show_if_needed(config) -> bool:
        """Show consent dialog if not previously accepted.

        Args:
            config: Config object with consent_accepted attribute.

        Returns:
            True if consent was given (or previously given), False to exit.
        """
        if getattr(config, 'consent_accepted', False):
            return True

        dialog = ConsentDialog()
        result = dialog.exec()

        if dialog.was_accepted:
            config.consent_accepted = True
            config.save()
            logger.info("User accepted consent notice")
            return True
        else:
            logger.info("User declined consent notice")
            return False
