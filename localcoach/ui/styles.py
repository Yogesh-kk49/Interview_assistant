# Copyright (c) 2026 YK Product. All rights reserved.
"""QSS styles for the LocalCoach UI."""

OVERLAY_STYLE = """
QWidget#overlay {
    background-color: rgba(11, 15, 25, 248);
    border: 1px solid rgba(56, 68, 85, 220);
    border-radius: 8px;
}

QWidget#overlay_clickthrough {
    background-color: rgba(11, 15, 25, 220);
    border: 2px solid rgba(255, 165, 0, 220);
    border-radius: 8px;
}

QWidget#pill {
    background-color: rgba(11, 15, 25, 250);
    border: 1px solid rgba(56, 68, 85, 220);
    border-radius: 12px;
}

QLabel#question_label {
    color: #94A3B8;
    font-size: 11px;
    font-weight: 500;
    padding: 3px 6px;
}

QScrollArea#scroll_area {
    background: transparent;
    border: none;
}

QWidget#scroll_content {
    background: transparent;
}

QScrollBar:vertical {
    background: rgba(15, 23, 42, 100);
    width: 6px;
    border-radius: 3px;
    margin: 2px 0px 2px 0px;
}

QScrollBar::handle:vertical {
    background: rgba(148, 163, 184, 180);
    min-height: 20px;
    border-radius: 3px;
}

QScrollBar::handle:vertical:hover {
    background: rgba(203, 213, 225, 220);
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
    background: none;
    border: none;
}

QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none;
    border: none;
}

QLabel#answer_label {
    color: #F8FAFC;
    font-size: 14px;
    font-weight: 450;
    padding: 6px 8px;
    line-height: 1.5;
}

QLabel#status_label {
    color: #38BDF8;
    font-size: 10px;
    font-weight: 500;
    padding: 1px 4px;
}

QLabel#recording_dot {
    color: #EF4444;
    font-size: 16px;
}

QLabel#latency_label {
    color: #4ADE80;
    font-size: 9px;
    padding: 1px 4px;
}

QPushButton#close_btn {
    background-color: transparent;
    color: #94A3B8;
    border: none;
    border-radius: 4px;
    font-size: 11px;
    font-weight: bold;
    padding: 0;
}

QPushButton#close_btn:hover {
    background-color: #EF4444;
    color: #FFFFFF;
}

QPushButton#collapse_btn {
    background-color: transparent;
    color: #94A3B8;
    border: none;
    border-radius: 4px;
    font-size: 10px;
    padding: 0;
}

QPushButton#collapse_btn:hover {
    background-color: rgba(255, 255, 255, 40);
    color: #FFFFFF;
}

QPushButton#settings_btn {
    background-color: transparent;
    color: #94A3B8;
    border: none;
    border-radius: 4px;
    font-size: 12px;
    padding: 0;
}

QPushButton#settings_btn:hover {
    background-color: rgba(255, 255, 255, 40);
    color: #FFFFFF;
}
"""

SETTINGS_STYLE = """
QDialog {
    background-color: #1e1e2e;
    color: #cdd6f4;
}

QLabel {
    color: #cdd6f4;
    font-size: 12px;
}

QGroupBox {
    color: #89b4fa;
    border: 1px solid #45475a;
    border-radius: 6px;
    margin-top: 8px;
    padding-top: 16px;
    font-weight: bold;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 3px;
}

QComboBox {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 4px;
    padding: 4px 8px;
    min-height: 24px;
}

QComboBox::drop-down {
    border: none;
    width: 20px;
}

QComboBox QAbstractItemView {
    background-color: #313244;
    color: #cdd6f4;
    selection-background-color: #45475a;
}

QLineEdit {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 4px;
    padding: 4px 8px;
}

QSpinBox, QDoubleSpinBox {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 4px;
    padding: 4px;
}

QPushButton {
    background-color: #45475a;
    color: #cdd6f4;
    border: 1px solid #585b70;
    border-radius: 4px;
    padding: 6px 16px;
    min-height: 24px;
}

QPushButton:hover {
    background-color: #585b70;
}

QPushButton:pressed {
    background-color: #313244;
}

QPushButton#primary_button {
    background-color: #89b4fa;
    color: #1e1e2e;
    font-weight: bold;
}

QPushButton#primary_button:hover {
    background-color: #74c7ec;
}

QPushButton#danger_button {
    background-color: #f38ba8;
    color: #1e1e2e;
}

QCheckBox {
    color: #cdd6f4;
    spacing: 8px;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 1px solid #45475a;
    border-radius: 3px;
    background-color: #313244;
}

QCheckBox::indicator:checked {
    background-color: #89b4fa;
    border-color: #89b4fa;
}

QSlider::groove:horizontal {
    height: 4px;
    background-color: #45475a;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    width: 16px;
    height: 16px;
    margin: -6px 0;
    background-color: #89b4fa;
    border-radius: 8px;
}

QTextEdit {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 4px;
}

QTabWidget::pane {
    border: 1px solid #45475a;
    border-radius: 4px;
    background-color: #1e1e2e;
}

QTabBar::tab {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    padding: 6px 16px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
}

QTabBar::tab:selected {
    background-color: #1e1e2e;
    border-bottom-color: #1e1e2e;
}

QScrollBar:vertical {
    background-color: #1e1e2e;
    width: 8px;
}

QScrollBar::handle:vertical {
    background-color: #45475a;
    border-radius: 4px;
    min-height: 20px;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""

HISTORY_STYLE = SETTINGS_STYLE + """
QTableWidget {
    background-color: #313244;
    color: #cdd6f4;
    gridline-color: #45475a;
    border: 1px solid #45475a;
    border-radius: 4px;
}

QTableWidget::item {
    padding: 4px 8px;
}

QTableWidget::item:selected {
    background-color: #45475a;
}

QHeaderView::section {
    background-color: #1e1e2e;
    color: #89b4fa;
    border: 1px solid #45475a;
    padding: 4px 8px;
    font-weight: bold;
}
"""

CONSENT_STYLE = """
QDialog {
    background-color: #1e1e2e;
    color: #cdd6f4;
}

QLabel {
    color: #cdd6f4;
}

QLabel#title_label {
    font-size: 18px;
    font-weight: bold;
    color: #89b4fa;
}

QLabel#consent_text {
    font-size: 12px;
    line-height: 1.6;
    padding: 16px;
}

QPushButton {
    background-color: #45475a;
    color: #cdd6f4;
    border: 1px solid #585b70;
    border-radius: 6px;
    padding: 8px 24px;
    font-size: 13px;
    min-height: 28px;
}

QPushButton#accept_button {
    background-color: #89b4fa;
    color: #1e1e2e;
    font-weight: bold;
}

QPushButton#accept_button:hover {
    background-color: #74c7ec;
}
"""
