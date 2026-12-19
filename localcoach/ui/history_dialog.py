# Copyright (c) 2026 YK Product. All rights reserved.
"""Session history viewer dialog for LocalCoach."""
import logging
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QTextEdit, QHeaderView,
    QMessageBox, QFileDialog, QSplitter, QComboBox,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor

from localcoach.ui.styles import HISTORY_STYLE
from localcoach.history.database import SessionDB

logger = logging.getLogger(__name__)


class HistoryDialog(QDialog):
    """Session history viewer with export and delete functionality."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("LocalCoach - Session History")
        self.setMinimumSize(700, 500)
        self.setStyleSheet(HISTORY_STYLE)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)

        self._db = SessionDB()
        self._setup_ui()
        self._load_sessions()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # Top bar with session selector
        top_bar = QHBoxLayout()

        top_bar.addWidget(QLabel("Session:"))
        self._session_combo = QComboBox()
        self._session_combo.addItem("All Sessions", "all")
        self._session_combo.currentIndexChanged.connect(self._on_session_changed)
        top_bar.addWidget(self._session_combo, 1)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._load_sessions)
        top_bar.addWidget(refresh_btn)

        layout.addLayout(top_bar)

        # Splitter: table on top, detail on bottom
        splitter = QSplitter(Qt.Vertical)

        # Question/Answer table
        self._table = QTableWidget()
        self._table.setColumnCount(5)
        self._table.setHorizontalHeaderLabels([
            "Time", "Type", "Question", "Answer", "Latency"
        ])
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self._table.setSelectionBehavior(QTableWidget.SelectRows)
        self._table.setSelectionMode(QTableWidget.SingleSelection)
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._table.currentItemChanged.connect(self._on_row_selected)
        splitter.addWidget(self._table)

        # Detail view
        self._detail_text = QTextEdit()
        self._detail_text.setReadOnly(True)
        self._detail_text.setPlaceholderText("Select an entry to view details.")
        splitter.addWidget(self._detail_text)

        splitter.setSizes([300, 200])
        layout.addWidget(splitter, 1)

        # Bottom buttons
        btn_layout = QHBoxLayout()

        export_md_btn = QPushButton("Export Markdown")
        export_md_btn.clicked.connect(self._export_markdown)
        btn_layout.addWidget(export_md_btn)

        export_csv_btn = QPushButton("Export Latency CSV")
        export_csv_btn.clicked.connect(self._export_csv)
        btn_layout.addWidget(export_csv_btn)

        btn_layout.addStretch()

        delete_btn = QPushButton("Delete All History")
        delete_btn.setObjectName("danger_button")
        delete_btn.clicked.connect(self._delete_all)
        btn_layout.addWidget(delete_btn)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        btn_layout.addWidget(close_btn)

        layout.addLayout(btn_layout)

    def _load_sessions(self):
        """Load session list and entries."""
        try:
            # Update session combo
            current = self._session_combo.currentData()
            self._session_combo.blockSignals(True)
            self._session_combo.clear()
            self._session_combo.addItem("All Sessions", "all")

            session_ids = self._db.get_session_ids()
            for sid in session_ids:
                self._session_combo.addItem(sid[:20] + "..." if len(sid) > 20 else sid, sid)

            # Restore selection
            idx = self._session_combo.findData(current)
            if idx >= 0:
                self._session_combo.setCurrentIndex(idx)
            self._session_combo.blockSignals(False)

            self._refresh_table()
        except Exception as e:
            logger.error(f"Failed to load sessions: {e}")

    def _on_session_changed(self):
        self._refresh_table()

    def _refresh_table(self):
        """Refresh the table with entries from the selected session."""
        try:
            session_id = self._session_combo.currentData()
            if session_id == "all":
                entries = self._db.get_all_sessions()
            else:
                entries = self._db.get_session(session_id)

            self._table.setRowCount(len(entries))

            type_colors = {
                'behavioural': QColor(100, 180, 255),
                'technical': QColor(180, 100, 255),
                'coding': QColor(100, 255, 100),
                'sql': QColor(255, 200, 100),
                'selenium': QColor(255, 150, 100),
                'api_testing': QColor(100, 255, 200),
                'hr': QColor(255, 100, 150),
                'system_design': QColor(200, 200, 100),
                'other': QColor(180, 180, 180),
            }

            for i, entry in enumerate(entries):
                # Time
                ts = entry.get('timestamp', '')
                if isinstance(ts, str) and len(ts) > 19:
                    ts = ts[:19]
                self._table.setItem(i, 0, QTableWidgetItem(str(ts)))

                # Type
                qtype = entry.get('question_type', 'other')
                type_item = QTableWidgetItem(qtype)
                color = type_colors.get(qtype, QColor(180, 180, 180))
                type_item.setForeground(color)
                self._table.setItem(i, 1, type_item)

                # Question (truncated)
                question = entry.get('question', '')
                q_display = question[:80] + "..." if len(question) > 80 else question
                self._table.setItem(i, 2, QTableWidgetItem(q_display))

                # Answer (truncated)
                answer = entry.get('answer', '')
                a_display = answer[:80] + "..." if len(answer) > 80 else answer
                self._table.setItem(i, 3, QTableWidgetItem(a_display))

                # Latency
                total_ms = entry.get('full_answer_time_ms', 0)
                latency_str = f"{total_ms:.0f}ms" if total_ms else "-"
                self._table.setItem(i, 4, QTableWidgetItem(latency_str))

            self._table.resizeColumnsToContents()

        except Exception as e:
            logger.error(f"Failed to refresh table: {e}")

    def _on_row_selected(self):
        """Show detail view for selected row."""
        row = self._table.currentRow()
        if row < 0:
            return

        try:
            session_id = self._session_combo.currentData()
            if session_id == "all":
                entries = self._db.get_all_sessions()
            else:
                entries = self._db.get_session(session_id)

            if row >= len(entries):
                return

            entry = entries[row]

            detail = []
            detail.append(f"Time: {entry.get('timestamp', 'N/A')}")
            detail.append(f"Type: {entry.get('question_type', 'N/A')}")
            detail.append(f"Session: {entry.get('session_id', 'N/A')}")
            detail.append("")
            detail.append("─" * 40)
            detail.append("QUESTION:")
            detail.append(entry.get('question', 'N/A'))
            detail.append("")
            detail.append("─" * 40)
            detail.append("ANSWER:")
            detail.append(entry.get('answer', 'N/A'))
            detail.append("")
            detail.append("─" * 40)
            detail.append("LATENCY:")
            detail.append(f"  Endpoint Wait:    {entry.get('endpoint_wait_ms', 0):.0f}ms")
            detail.append(f"  STT Time:         {entry.get('stt_time_ms', 0):.0f}ms")
            detail.append(f"  Detection Time:   {entry.get('detection_time_ms', 0):.0f}ms")
            detail.append(f"  LLM First Token:  {entry.get('llm_first_token_ms', 0):.0f}ms")
            detail.append(f"  First Visible:    {entry.get('first_visible_word_ms', 0):.0f}ms")
            detail.append(f"  Full Answer:      {entry.get('full_answer_time_ms', 0):.0f}ms")

            self._detail_text.setPlainText("\n".join(detail))

        except Exception as e:
            self._detail_text.setPlainText(f"Error loading detail: {e}")

    def _export_markdown(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Session History", "session_history.md",
            "Markdown Files (*.md)"
        )
        if path:
            try:
                from pathlib import Path
                session_id = self._session_combo.currentData()
                sid = None if session_id == "all" else session_id
                md_text = self._db.export_markdown(session_id=sid)
                Path(path).write_text(md_text, encoding="utf-8")
                QMessageBox.information(self, "Export", f"History exported to:\n{path}")
            except Exception as e:
                logger.exception("Failed to export session history: %s", e)
                QMessageBox.warning(self, "Export Error", "Failed to export history. See localcoach.log for details.")

    def _export_csv(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Latency CSV", "latency_data.csv",
            "CSV Files (*.csv)"
        )
        if path:
            try:
                self._db.export_latency_csv(path)
                QMessageBox.information(self, "Export", f"Latency data exported to:\n{path}")
            except Exception as e:
                logger.exception("Failed to export latency CSV: %s", e)
                QMessageBox.warning(self, "Export Error", "Failed to export latency data. See localcoach.log for details.")

    def _delete_all(self):
        reply = QMessageBox.question(
            self, "Delete All History",
            "Are you sure you want to delete ALL session history?\n"
            "This action cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            try:
                self._db.delete_all()
                self._load_sessions()
                self._detail_text.clear()
                QMessageBox.information(self, "Deleted", "All history has been deleted.")
            except Exception as e:
                QMessageBox.warning(self, "Error", f"Failed to delete: {e}")
