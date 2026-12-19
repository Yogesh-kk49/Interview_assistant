# Copyright (c) 2026 YK Product. All rights reserved.
"""Settings dialog for LocalCoach."""
import logging
import os
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QSlider, QSpinBox, QDoubleSpinBox, QCheckBox,
    QLineEdit, QGroupBox, QTabWidget, QWidget, QFileDialog,
    QFormLayout, QTextEdit, QMessageBox, QListWidget, QListWidgetItem,
    QAbstractItemView,
)
from PySide6.QtCore import Qt, Signal
from localcoach.ui.styles import SETTINGS_STYLE
from localcoach.constants import (
    DEFAULT_HOTKEYS, STT_BACKENDS,
    DEFAULT_MODEL, FALLBACK_MODEL, DEFAULT_OLLAMA_URL,
    validate_ollama_url,
)

logger = logging.getLogger(__name__)


class SettingsDialog(QDialog):
    """Settings dialog opened from the tray menu."""

    settings_changed = Signal(dict)

    def __init__(self, config, device_manager=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("LocalCoach Settings")
        self.setMinimumSize(560, 520)
        self.setStyleSheet(SETTINGS_STYLE)
        self.setWindowFlags(
            (self.windowFlags() & ~Qt.WindowContextHelpButtonHint) | Qt.WindowStaysOnTopHint
        )

        self._config = config
        self._device_manager = device_manager
        self._setup_ui()
        self._load_from_config()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        tabs = QTabWidget()
        tabs.addTab(self._create_audio_tab(), "🎤 Audio")
        tabs.addTab(self._create_stt_tab(), "🗣 Speech-to-Text")
        tabs.addTab(self._create_llm_tab(), "🤖 LLM")
        tabs.addTab(self._create_documents_tab(), "📄 Documents")
        tabs.addTab(self._create_overlay_tab(), "🖥 Overlay")
        tabs.addTab(self._create_hotkeys_tab(), "⌨ Hotkeys")
        tabs.addTab(self._create_latency_tab(), "⏱ Latency")

        layout.addWidget(tabs)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)

        apply_btn = QPushButton("Apply")
        apply_btn.setObjectName("primary_button")
        apply_btn.clicked.connect(self._apply_settings)
        btn_layout.addWidget(apply_btn)

        layout.addLayout(btn_layout)

    def _create_audio_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        group = QGroupBox("Audio Capture (WASAPI Loopback)")
        form = QFormLayout()

        self._device_combo = QComboBox()
        self._device_combo.addItem("Follow default output", "default")
        if self._device_manager:
            try:
                devices = self._device_manager.list_loopback_devices()
                for dev in devices:
                    label = f"{dev.name} ({dev.sample_rate}Hz, {dev.channels}ch)"
                    if dev.is_default:
                        label += " [Default]"
                    self._device_combo.addItem(label, dev.name)
            except Exception as e:
                logger.warning(f"Could not list audio devices: {e}")

        form.addRow("Capture Device:", self._device_combo)

        test_btn = QPushButton("Test Device (2s)")
        test_btn.clicked.connect(self._test_device)
        form.addRow("", test_btn)

        self._mic_combo = QComboBox()
        self._mic_combo.addItem("None (disabled) — loopback only [Recommended]", "none")
        self._mic_combo.addItem("Follow default microphone", "default")
        if self._device_manager:
            try:
                mics = self._device_manager.list_input_devices()
                for dev in mics:
                    label = f"{dev.name} ({dev.sample_rate}Hz)"
                    if dev.is_default:
                        label += " [Default]"
                    self._mic_combo.addItem(label, dev.name)
            except Exception as e:
                logger.warning(f"Could not list input devices: {e}")

        form.addRow("Microphone (You):", self._mic_combo)

        test_mic_btn = QPushButton("Test Microphone (2s)")
        test_mic_btn.clicked.connect(self._test_mic)
        form.addRow("", test_mic_btn)

        self._endpoint_spin = QDoubleSpinBox()
        self._endpoint_spin.setRange(0.2, 3.0)
        self._endpoint_spin.setSingleStep(0.05)
        self._endpoint_spin.setSuffix(" s")
        self._endpoint_spin.setDecimals(2)
        form.addRow("Endpoint Pause:", self._endpoint_spin)

        group.setLayout(form)
        layout.addWidget(group)
        layout.addStretch()
        return widget

    def _create_stt_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        group = QGroupBox("Speech-to-Text Backend")
        form = QFormLayout()

        self._stt_combo = QComboBox()
        for backend in STT_BACKENDS:
            self._stt_combo.addItem(backend, backend)
        form.addRow("Backend:", self._stt_combo)

        info_label = QLabel(
            "• distil-large-v3: Best accuracy, ~3 GB VRAM (default)\n"
            "• large-v3-turbo: Faster, slightly less accurate\n"
            "• parakeet-tdt-0.6b: NVIDIA model, requires sherpa-onnx\n"
            "• small.en (CPU): No GPU needed, lower accuracy"
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: #a6adc8; font-size: 11px; padding: 8px;")
        form.addRow(info_label)

        group.setLayout(form)
        layout.addWidget(group)
        layout.addStretch()
        return widget

    def _create_llm_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        group = QGroupBox("Ollama LLM")
        form = QFormLayout()

        self._ollama_url = QLineEdit()
        self._ollama_url.setPlaceholderText("http://localhost:11434")
        form.addRow("Ollama URL:", self._ollama_url)

        self._model_edit = QLineEdit()
        self._model_edit.setPlaceholderText(DEFAULT_MODEL)
        form.addRow("Model:", self._model_edit)

        self._fallback_edit = QLineEdit()
        self._fallback_edit.setPlaceholderText(FALLBACK_MODEL)
        form.addRow("Fallback Model:", self._fallback_edit)

        self._length_combo = QComboBox()
        self._length_combo.addItem("Short (20-30 words)", "short")
        self._length_combo.addItem("Medium (30-60 words)", "medium")
        self._length_combo.addItem("Long (60-100 words)", "long")
        form.addRow("Answer Length:", self._length_combo)

        group.setLayout(form)
        layout.addWidget(group)
        layout.addStretch()
        return widget

    def _create_documents_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        group = QGroupBox("Resume & Target Role")
        form = QFormLayout()

        resume_row = QHBoxLayout()
        self._resume_path = QLineEdit()
        self._resume_path.setPlaceholderText("Upload candidate resume (PDF, DOCX, TXT, MD)")
        self._resume_path.setReadOnly(True)
        resume_row.addWidget(self._resume_path)
        resume_browse = QPushButton("Browse Resume")
        resume_browse.clicked.connect(self._browse_resume_file)
        resume_row.addWidget(resume_browse)
        resume_clear = QPushButton("Clear")
        resume_clear.clicked.connect(lambda: self._resume_path.clear())
        resume_row.addWidget(resume_clear)
        form.addRow("Resume File:", resume_row)

        jd_row = QHBoxLayout()
        self._jd_path = QLineEdit()
        self._jd_path.setPlaceholderText("Target job description (PDF, DOCX, TXT, MD)")
        self._jd_path.setReadOnly(True)
        jd_row.addWidget(self._jd_path)
        jd_browse = QPushButton("Browse JD")
        jd_browse.clicked.connect(lambda: self._browse_file(self._jd_path))
        jd_row.addWidget(jd_browse)
        jd_clear = QPushButton("Clear")
        jd_clear.clicked.connect(lambda: self._jd_path.clear())
        jd_row.addWidget(jd_clear)
        form.addRow("Job Description:", jd_row)

        group.setLayout(form)
        layout.addWidget(group)

        # Dedicated Project Details & Experience section — supports multiple files
        proj_group = QGroupBox("Project Codebases (ZIP / PDF / DOCX / TXT) — Add Multiple")
        proj_layout = QVBoxLayout()

        # List widget showing all added project files
        self._projects_list = QListWidget()
        self._projects_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self._projects_list.setMinimumHeight(90)
        self._projects_list.setMaximumHeight(130)
        self._projects_list.setToolTip("All listed project files will be loaded and merged for context.")
        proj_layout.addWidget(QLabel("Project Files (all will be loaded):"))
        proj_layout.addWidget(self._projects_list)

        # Buttons: Add ZIP, Add File, Remove selected
        proj_btn_row = QHBoxLayout()
        proj_add_zip = QPushButton("📦 Add Project ZIP")
        proj_add_zip.setObjectName("primary_button")
        proj_add_zip.clicked.connect(lambda: self._add_project_file(zip_only=True))
        proj_btn_row.addWidget(proj_add_zip)

        proj_add_file = QPushButton("Add File")
        proj_add_file.clicked.connect(lambda: self._add_project_file(zip_only=False))
        proj_btn_row.addWidget(proj_add_file)

        proj_remove = QPushButton("Remove Selected")
        proj_remove.clicked.connect(self._remove_selected_project)
        proj_btn_row.addWidget(proj_remove)

        proj_clear_all = QPushButton("Clear All")
        proj_clear_all.clicked.connect(lambda: self._projects_list.clear())
        proj_btn_row.addWidget(proj_clear_all)
        proj_layout.addLayout(proj_btn_row)

        self._projects_edit = QTextEdit()
        self._projects_edit.setPlaceholderText(
            "Paste or type additional project details, tech stacks, and achievements here...\n\n"
            "Example:\n"
            "Project: Real-time Interview Assistant\n"
            "Tech Stack: Python, PySide6, PyTorch, Faster-Whisper, Ollama\n"
            "Details: Architected low-latency streaming pipeline with VAD segmentation and local LLM prompt caching."
        )
        self._projects_edit.setMinimumHeight(90)
        proj_layout.addWidget(QLabel("Project Notes (optional — extra context):"))
        proj_layout.addWidget(self._projects_edit)

        proj_group.setLayout(proj_layout)
        layout.addWidget(proj_group)

        # STT Custom Technical Terms
        terms_group = QGroupBox("Technical Vocabulary")
        terms_form = QFormLayout()
        self._terms_edit = QTextEdit()
        self._terms_edit.setPlaceholderText(
            "Additional technical terms to boost STT recognition (one per line)\n"
            "e.g. Django, Selenium, pytest, PostgreSQL, GraphQL, Docker"
        )
        self._terms_edit.setMaximumHeight(70)
        terms_form.addRow("Custom Terms:", self._terms_edit)
        terms_group.setLayout(terms_form)
        layout.addWidget(terms_group)

        # Prominent Save & Index Button
        index_btn_row = QHBoxLayout()
        index_btn = QPushButton("💾 Save & Index Candidate Background")
        index_btn.setObjectName("primary_button")
        index_btn.clicked.connect(self._apply_settings)
        index_btn_row.addStretch()
        index_btn_row.addWidget(index_btn)
        layout.addLayout(index_btn_row)

        layout.addStretch()
        return widget

    def _create_overlay_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        group = QGroupBox("Overlay Appearance")
        form = QFormLayout()

        self._opacity_slider = QSlider(Qt.Horizontal)
        self._opacity_slider.setRange(10, 100)
        self._opacity_slider.setTickInterval(5)
        self._opacity_label = QLabel("85%")
        self._opacity_slider.valueChanged.connect(
            lambda v: self._opacity_label.setText(f"{v}%")
        )
        opacity_row = QHBoxLayout()
        opacity_row.addWidget(self._opacity_slider)
        opacity_row.addWidget(self._opacity_label)
        form.addRow("Opacity:", opacity_row)

        self._font_spin = QSpinBox()
        self._font_spin.setRange(8, 32)
        self._font_spin.setSuffix(" px")
        form.addRow("Font Size:", self._font_spin)

        self._show_latency = QCheckBox("Show latency information")
        form.addRow("", self._show_latency)

        self._save_history = QCheckBox("Save session history")
        form.addRow("", self._save_history)

        self._hide_screen_share = QCheckBox("Hide overlay during screen sharing (Zoom, Meet, Teams)")
        self._hide_screen_share.setToolTip(
            "Uses Windows WDA_EXCLUDEFROMCAPTURE: the overlay stays completely visible on your monitor, "
            "but is invisible to anyone viewing your screen share in Zoom, Google Meet, Teams, or Discord."
        )
        form.addRow("", self._hide_screen_share)

        group.setLayout(form)
        layout.addWidget(group)
        layout.addStretch()
        return widget

    def _create_hotkeys_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        group = QGroupBox("Global Hotkeys")
        form = QFormLayout()

        self._hotkey_edits = {}
        hotkey_labels = {
            "toggle_listening": "Toggle Listening",
            "answer_last": "Re-answer Last",
            "shorter": "Shorter Answer",
            "longer": "Longer Answer",
            "clear": "Clear Display",
            "show_hide_overlay": "Show/Hide Overlay",
            "click_through": "Click-Through Mode",
        }

        for action, label in hotkey_labels.items():
            edit = QLineEdit()
            edit.setPlaceholderText(DEFAULT_HOTKEYS.get(action, ""))
            self._hotkey_edits[action] = edit
            form.addRow(f"{label}:", edit)

        reset_btn = QPushButton("Reset to Defaults")
        reset_btn.clicked.connect(self._reset_hotkeys)
        form.addRow("", reset_btn)

        group.setLayout(form)
        layout.addWidget(group)
        layout.addStretch()
        return widget

    def _create_latency_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        group = QGroupBox("Latency Report")
        latency_layout = QVBoxLayout()

        self._latency_text = QTextEdit()
        self._latency_text.setReadOnly(True)
        self._latency_text.setPlaceholderText("No latency data yet. Answer some questions first.")
        latency_layout.addWidget(self._latency_text)

        btn_row = QHBoxLayout()
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._refresh_latency)
        btn_row.addWidget(refresh_btn)

        export_btn = QPushButton("Export CSV")
        export_btn.clicked.connect(self._export_latency_csv)
        btn_row.addWidget(export_btn)

        btn_row.addStretch()
        latency_layout.addLayout(btn_row)

        group.setLayout(latency_layout)
        layout.addWidget(group)
        return widget

    def _load_from_config(self):
        """Load current settings from config."""
        c = self._config

        device = getattr(c, 'audio_device', 'default')
        idx = self._device_combo.findData(device)
        if idx >= 0:
            self._device_combo.setCurrentIndex(idx)

        mic = getattr(c, 'mic_device', None)
        mic_key = mic if mic else 'none'  # None/null config → show "None (disabled)"
        idx = self._mic_combo.findData(mic_key)
        if idx >= 0:
            self._mic_combo.setCurrentIndex(idx)

        self._endpoint_spin.setValue(getattr(c, 'endpoint_pause', 0.55))

        stt = getattr(c, 'stt_backend', 'faster-whisper-distil-large-v3')
        idx = self._stt_combo.findData(stt)
        if idx >= 0:
            self._stt_combo.setCurrentIndex(idx)

        self._ollama_url.setText(getattr(c, 'ollama_url', 'http://localhost:11434'))
        self._model_edit.setText(getattr(c, 'model', DEFAULT_MODEL))
        self._fallback_edit.setText(getattr(c, 'fallback_model', FALLBACK_MODEL))

        length = getattr(c, 'answer_length', 'medium')
        idx = self._length_combo.findData(length)
        if idx >= 0:
            self._length_combo.setCurrentIndex(idx)

        self._resume_path.setText(getattr(c, 'resume_path', '') or '')
        self._jd_path.setText(getattr(c, 'jd_path', '') or '')

        # Load all project paths into the list widget
        self._projects_list.clear()
        all_paths: list[str] = list(getattr(c, 'projects_paths', []) or [])
        # Also include legacy single projects_path if not already in the list
        legacy = getattr(c, 'projects_path', None) or ''
        if legacy and legacy not in all_paths:
            all_paths.insert(0, legacy)
        for p in all_paths:
            if p:
                self._projects_list.addItem(QListWidgetItem(p))

        self._projects_edit.setPlainText(getattr(c, 'projects_text', '') or '')
        terms = getattr(c, 'initial_prompt_terms', [])
        self._terms_edit.setPlainText("\n".join(terms) if terms else "")

        self._opacity_slider.setValue(int(getattr(c, 'overlay_opacity', 0.96) * 100))
        self._font_spin.setValue(getattr(c, 'overlay_font_size', 14))
        self._show_latency.setChecked(getattr(c, 'show_latency', True))
        self._save_history.setChecked(getattr(c, 'save_history', True))
        self._hide_screen_share.setChecked(getattr(c, 'hide_from_screen_share', True))

        hotkeys = getattr(c, 'hotkeys', DEFAULT_HOTKEYS)
        for action, edit in self._hotkey_edits.items():
            edit.setText(hotkeys.get(action, DEFAULT_HOTKEYS.get(action, '')))

    def _apply_settings(self):
        """Apply settings to config and emit signal."""
        c = self._config

        raw_url = self._ollama_url.text().strip() or DEFAULT_OLLAMA_URL
        try:
            validated_url = validate_ollama_url(raw_url)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Ollama URL", str(exc))
            return

        c.audio_device = self._device_combo.currentData()
        mic_data = self._mic_combo.currentData()
        c.mic_device = mic_data if mic_data != 'none' else None
        c.endpoint_pause = self._endpoint_spin.value()
        c.stt_backend = self._stt_combo.currentData()
        c.ollama_url = validated_url
        c.model = self._model_edit.text().strip() or DEFAULT_MODEL
        c.fallback_model = self._fallback_edit.text().strip() or FALLBACK_MODEL
        c.answer_length = self._length_combo.currentData()
        c.resume_path = self._resume_path.text() or None
        c.jd_path = self._jd_path.text() or None

        # Collect all project paths from the list widget
        all_proj_paths = [
            self._projects_list.item(i).text()
            for i in range(self._projects_list.count())
            if self._projects_list.item(i).text().strip()
        ]
        c.projects_paths = all_proj_paths
        # Keep legacy single path as first item for back-compat
        c.projects_path = all_proj_paths[0] if all_proj_paths else None
        c.projects_text = self._projects_edit.toPlainText().strip()

        terms_text = self._terms_edit.toPlainText().strip()
        c.initial_prompt_terms = [t.strip() for t in terms_text.split("\n") if t.strip()] if terms_text else []

        c.overlay_opacity = self._opacity_slider.value() / 100.0
        c.overlay_font_size = self._font_spin.value()
        c.show_latency = self._show_latency.isChecked()
        c.save_history = self._save_history.isChecked()
        c.hide_from_screen_share = self._hide_screen_share.isChecked()

        hotkeys = {}
        for action, edit in self._hotkey_edits.items():
            text = edit.text().strip()
            hotkeys[action] = text if text else DEFAULT_HOTKEYS.get(action, '')
        c.hotkeys = hotkeys

        c.save()
        self.settings_changed.emit(c.to_dict())
        self.accept()

    def _browse_resume_file(self):
        """Open file dialog for resume with automatic term extraction preview."""
        filter_str = (
            "Supported Documents (*.pdf *.docx *.txt *.md);;"
            "PDF Documents (*.pdf);;"
            "Word Documents (*.docx);;"
            "Text / Markdown (*.txt *.md);;"
            "All Files (*)"
        )
        path, _ = QFileDialog.getOpenFileName(self, "Select Candidate Resume", "", filter_str)
        if path:
            self._resume_path.setText(path)
            try:
                from localcoach.documents.loaders import load_document, extract_technical_terms
                text = load_document(path)
                terms = extract_technical_terms(text)
                if terms:
                    existing = [t.strip() for t in self._terms_edit.toPlainText().splitlines() if t.strip()]
                    merged = list(dict.fromkeys(existing + terms[:25]))
                    self._terms_edit.setPlainText("\n".join(merged))
                QMessageBox.information(
                    self, "Resume Selected",
                    f"✅ Resume selected successfully:\n\n"
                    f"{os.path.basename(path)}\n\n"
                    f"• Loaded {len(text)} characters.\n"
                    f"• Discovered {len(terms)} technical skills added to vocabulary.\n\n"
                    f"Click 'Save & Index Candidate Background' to activate."
                )
            except Exception as e:
                logger.debug(f"Could not preview resume: {e}")

    def _add_project_file(self, zip_only: bool = False):
        """Open file dialog and add project file(s) to the multi-file list."""
        if zip_only:
            filter_str = "Codebase ZIP Archives (*.zip);;All Files (*)"
            title = "Add Project Codebase (ZIP Archive)"
        else:
            filter_str = (
                "All Supported Project Files (*.zip *.pdf *.docx *.txt *.md);;"
                "Codebase ZIP Archives (*.zip);;"
                "Documents (*.pdf *.docx *.txt *.md);;"
                "All Files (*)"
            )
            title = "Add Project File or Codebase ZIP"

        paths, _ = QFileDialog.getOpenFileNames(self, title, "", filter_str)
        if not paths:
            return

        added_names: list[str] = []
        new_terms: list[str] = []

        existing_paths = [
            self._projects_list.item(i).text()
            for i in range(self._projects_list.count())
        ]

        for path in paths:
            if path in existing_paths:
                continue

            self._projects_list.addItem(QListWidgetItem(path))
            existing_paths.append(path)
            added_names.append(os.path.basename(path))

            # Auto-extract terms if ZIP or text
            if path.lower().endswith(".zip"):
                try:
                    from localcoach.documents.loaders import load_project_zip, extract_technical_terms
                    summary = load_project_zip(path)
                    terms = extract_technical_terms(summary)
                    if terms:
                        new_terms.extend(terms)
                except Exception as e:
                    logger.warning(f"Could not extract terms from ZIP '{path}': {e}")
            else:
                try:
                    from localcoach.documents.loaders import load_document, extract_technical_terms
                    text = load_document(path)
                    terms = extract_technical_terms(text)
                    if terms:
                        new_terms.extend(terms)
                except Exception as e:
                    logger.debug(f"Could not extract terms from '{path}': {e}")

        if new_terms:
            existing_terms = [t.strip() for t in self._terms_edit.toPlainText().splitlines() if t.strip()]
            merged = list(dict.fromkeys(existing_terms + new_terms[:30]))
            self._terms_edit.setPlainText("\n".join(merged))

        if added_names:
            msg = "✅ Added " + f"{len(added_names)} project file(s):\n\n• " + "\n• ".join(added_names)
            msg += "\n\nAll listed projects will be indexed together for questions about your experience.\nClick 'Apply' to activate."
            QMessageBox.information(self, "Project Files Added", msg)

    def _remove_selected_project(self):
        """Remove the currently selected project from the list."""
        row = self._projects_list.currentRow()
        if row >= 0:
            self._projects_list.takeItem(row)

    def _browse_project_file(self, zip_only: bool = False):
        """Legacy stub — delegates to _add_project_file for back-compat."""
        self._add_project_file(zip_only=zip_only)

    def _browse_file(self, line_edit: QLineEdit, filter_str: str = "Documents (*.pdf *.docx *.txt *.md);;All Files (*)"):
        path, _ = QFileDialog.getOpenFileName(self, "Select File", "", filter_str)
        if path:
            line_edit.setText(path)

    def _test_device(self):
        if not self._device_manager:
            QMessageBox.warning(self, "Error", "Device manager not available.")
            return

        device_name = self._device_combo.currentData()
        if device_name == "default":
            try:
                dev = self._device_manager.get_default_loopback()
                if dev is None:
                    QMessageBox.warning(self, "Error", "No default loopback device found.")
                    return
                device_idx = dev.index
            except Exception as e:
                logger.warning("Could not get default device: %s", e)
                QMessageBox.warning(self, "Error", "Could not access default audio device.")
                return
        else:
            dev = self._device_manager.get_device_by_name(device_name)
            if dev is None:
                QMessageBox.warning(self, "Error", f"Device '{device_name}' not found.")
                return
            device_idx = dev.index

        try:
            result = self._device_manager.test_device(device_idx, duration=2.0)
            if result['success']:
                level_msg = '⚠ Signal is very quiet' if result['rms_level'] < 0.001 else '🔊 Signal detected'
                QMessageBox.information(
                    self, "Device Test",
                    f"✅ Device test successful!\n\n"
                    f"Peak Level: {result['peak_level']:.4f}\n"
                    f"RMS Level: {result['rms_level']:.4f}\n"
                    f"Sample Rate: {result['sample_rate']} Hz\n"
                    f"Channels: {result['channels']}\n\n"
                    f"{level_msg}"
                )
            else:
                QMessageBox.warning(self, "Device Test", "❌ Device test failed. Check audio device selection.")
        except Exception as e:
            logger.warning("Device test failed: %s", e)
            QMessageBox.warning(self, "Device Test", "❌ Device test encountered an error. Check logs.")

    def _test_mic(self):
        if not self._device_manager:
            QMessageBox.warning(self, "Error", "Device manager not available.")
            return

        mic_name = self._mic_combo.currentData()
        if not mic_name or mic_name == "none":
            QMessageBox.information(self, "Microphone Test", "Microphone is set to 'None (disabled)'. Select a microphone first.")
            return

        if mic_name == "default":
            dev = self._device_manager.get_default_input()
        else:
            dev = self._device_manager.get_device_by_name(mic_name)

        if dev is None:
            QMessageBox.warning(self, "Error", f"Microphone '{mic_name}' not found.")
            return

        try:
            result = self._device_manager.test_device(dev.index, duration=2.0)
            if result['success']:
                level_msg = '⚠ Very quiet — please speak closer to microphone' if result['rms_level'] < 0.001 else '🔊 Voice/audio signal detected'
                QMessageBox.information(
                    self, "Microphone Test",
                    f"✅ Microphone test successful!\n\n"
                    f"Device: {dev.name}\n"
                    f"Peak Level: {result['peak_level']:.4f}\n"
                    f"RMS Level: {result['rms_level']:.4f}\n"
                    f"Sample Rate: {result['sample_rate']} Hz\n"
                    f"Channels: {result['channels']}\n\n"
                    f"{level_msg}"
                )
            else:
                QMessageBox.warning(self, "Microphone Test", "❌ Microphone test failed. Check microphone selection.")
        except Exception as e:
            logger.warning("Microphone test failed: %s", e)
            QMessageBox.warning(self, "Microphone Test", "❌ Microphone test encountered an error. Check logs.")

    def _reset_hotkeys(self):
        for action, edit in self._hotkey_edits.items():
            edit.setText(DEFAULT_HOTKEYS.get(action, ''))

    def _refresh_latency(self):
        try:
            from localcoach.history.database import SessionDB
            db = SessionDB()
            stats = db.get_latency_stats()
            if not stats:
                self._latency_text.setPlainText("No latency data available.")
                return

            lines = ["Latency Report (p50 / p90)", "=" * 40]
            metric_labels = {
                'endpoint_wait_ms': 'Endpoint Wait',
                'stt_time_ms': 'STT Processing',
                'detection_time_ms': 'Question Detection',
                'llm_first_token_ms': 'LLM First Token',
                'first_visible_word_ms': 'First Visible Word',
                'full_answer_time_ms': 'Full Answer',
            }
            for key, label in metric_labels.items():
                if key in stats:
                    p50 = stats[key].get('p50', 0)
                    p90 = stats[key].get('p90', 0)
                    lines.append(f"{label:.<25} {p50:>7.0f}ms / {p90:>7.0f}ms")

            self._latency_text.setPlainText("\n".join(lines))
        except Exception as e:
            logger.warning("Error loading latency data: %s", e)
            self._latency_text.setPlainText("Error loading latency data. Check logs.")

    def _export_latency_csv(self):
        try:
            from localcoach.history.database import SessionDB
            db = SessionDB()
            path, _ = QFileDialog.getSaveFileName(
                self, "Export Latency CSV", "latency_report.csv",
                "CSV Files (*.csv)"
            )
            if path:
                db.export_latency_csv(path)
                QMessageBox.information(self, "Export", f"Latency data exported to:\n{path}")
        except Exception as e:
            logger.warning("Failed to export latency CSV: %s", e)
            QMessageBox.warning(self, "Export Error", "Failed to export latency data. Check logs.")
