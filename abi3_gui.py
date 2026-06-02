#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ABIF (.ab1) File Modifier - PySide6 GUI Application
A desktop application for modifying DNA sequencing data in ABIF files.
"""

import sys
import os
from pathlib import Path

import struct
import numpy as np
from scipy.signal import find_peaks
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QFileDialog, QSpinBox,
    QGroupBox, QMessageBox, QProgressBar, QFrame, QSplitter
)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont, QIcon


class ABIFEntry:
    def __init__(self, tag, number, etype, esize, count, size, offset, data):
        self.tag = tag
        self.number = number
        self.etype = etype
        self.esize = esize
        self.count = count
        self.size = size
        self.offset = offset
        self.data = data


class ABIF:
    """ABIF file reader and modifier."""

    def __init__(self, file):
        self.signal = None
        self.data = None
        self.tags = None
        self.dir_count = None
        self.dir_offset = None
        self.file = file
        self.entries = []

    def read(self):
        with open(self.file, "rb") as f:
            self.data = f.read()
        if self.data[:4] != b"ABIF":
            raise ValueError("Not ABI file")
        self.dir_offset = struct.unpack(">I", self.data[26:30])[0]
        self.dir_count = struct.unpack(">I", self.data[18:22])[0]
        self.tags = {}
        for i in range(self.dir_count):
            base = self.dir_offset + i * 28
            entry = self.data[base:base+28]
            tag = entry[0:4].decode()
            number = struct.unpack(">I", entry[4:8])[0]
            etype = struct.unpack(">H", entry[8:10])[0]
            esize = struct.unpack(">H", entry[10:12])[0]
            count = struct.unpack(">I", entry[12:16])[0]
            size = struct.unpack(">I", entry[16:20])[0]
            offset = struct.unpack(">I", entry[20:24])[0]
            self.tags[f"{tag}{number}"] = (offset, size)
            raw = self.data[offset:offset + size]
            self.entries.append(
                ABIFEntry(tag, number, etype, esize, count, size, offset, raw)
            )
        return self

    def shift_signal(self, signal, k):
        self.signal = signal
        result = np.zeros_like(signal)
        if k > 0:
            result[k:] = signal[:-k]
        elif k < 0:
            result[:k] = signal[-k:]
        else:
            result = signal.copy()
        return result

    def modify_ploc(self, shift=30):
        c_index = []
        for e in self.entries:
            if e.tag == "PBAS" and e.number == 1:
                bases = e.data.decode(errors="ignore")
                for i, b in enumerate(bases):
                    if b == "C":
                        c_index.append(i)
        for e in self.entries:
            if e.tag == "PLOC":
                arr = np.frombuffer(e.data, dtype=">u2").copy()
                for i in c_index:
                    arr[i] = arr[i] + shift
                e.data = arr.astype(">u2").tobytes()
                e.size = len(e.data)
                self.data = bytearray(self.data)
                key = f"{e.tag}{e.number}"
                o, s = self.tags[key]
                self.data[o:o+s] = e.data
                self.data = bytes(self.data)

    def get_fwo(self, key):
        o, s = self.tags[key]
        bases = self.data[o:o + s]
        bases = bases.decode(errors="ignore")
        return bases

    def get(self, key):
        o, s = self.tags[key]
        return np.frombuffer(self.data[o:o+s], dtype=">u2")

    def set(self, key, arr):
        o, s = self.tags[key]
        new = arr.astype(">u2").tobytes()
        if len(new) != s:
            raise ValueError("ABI fixed-size constraint violated")
        self.data = bytearray(self.data)
        self.data[o:o+s] = new
        self.data = bytes(self.data)

    def write(self, out_file):
        with open(out_file, "wb") as f:
            f.write(self.data)


def shift_signal(signal, k):
    """Shift signal by k positions."""
    out = np.zeros_like(signal)
    if k > 0:
        out[k:] = signal[:-k]
    elif k < 0:
        out[:k] = signal[-k:]
    else:
        out = signal.copy()
    return out


class ProcessingThread(QThread):
    """Background thread for processing ABIF files."""

    progress = Signal(int)
    message = Signal(str)
    finished = Signal(bool, str)

    def __init__(self, input_file, output_file, shift_value):
        super().__init__()
        self.input_file = input_file
        self.output_file = output_file
        self.shift_value = shift_value

    def run(self):
        try:
            self.progress.emit(10)
            self.message.emit("Reading ABIF file...")

            abi = ABIF(self.input_file).read()
            self.progress.emit(30)
            self.message.emit("Processing C channel data...")

            # Get FWO and channel data
            fwo_ = abi.get_fwo("FWO_1")
            G = abi.get("DATA9")
            A = abi.get("DATA10")
            T = abi.get("DATA11")
            C = abi.get("DATA12")

            self.progress.emit(50)
            self.message.emit(f"Shifting C channel by {self.shift_value} positions...")

            # Shift C channel
            C = shift_signal(C, self.shift_value)

            self.progress.emit(70)
            self.message.emit("Updating PLOC values...")

            # Modify PLOC
            abi.modify_ploc(self.shift_value)

            self.progress.emit(85)
            self.message.emit("Writing output file...")

            # Write back
            abi.set("DATA12", C)
            abi.write(self.output_file)

            self.progress.emit(100)
            self.finished.emit(True, f"Successfully saved to: {self.output_file}")

        except Exception as e:
            self.finished.emit(False, f"Error: {str(e)}")


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("ABIF File Modifier")
        self.setMinimumSize(800, 600)
        self.setStyleSheet(self.load_stylesheet())
        self.init_ui()

    def load_stylesheet(self):
        """Load modern dark theme stylesheet."""
        return """
        QMainWindow, QWidget {
            background-color: #1e1e2e;
            color: #cdd6f4;
            font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif;
            font-size: 13px;
        }

        QGroupBox {
            background-color: #2a2a3e;
            border: 2px solid #45475a;
            border-radius: 8px;
            margin-top: 12px;
            padding-top: 15px;
            font-weight: bold;
        }

        QGroupBox::title {
            subcontrol-origin: margin;
            left: 12px;
            padding: 0 8px;
            color: #89b4fa;
        }

        QLabel {
            color: #cdd6f4;
            font-size: 13px;
        }

        QLineEdit {
            background-color: #313244;
            border: 1px solid #45475a;
            border-radius: 5px;
            padding: 8px 12px;
            color: #cdd6f4;
            font-size: 13px;
        }

        QLineEdit:focus {
            border: 1px solid #89b4fa;
        }

        QPushButton {
            background-color: #45475a;
            border: none;
            border-radius: 6px;
            padding: 10px 20px;
            color: #cdd6f4;
            font-weight: bold;
            font-size: 13px;
        }

        QPushButton:hover {
            background-color: #585b70;
        }

        QPushButton:pressed {
            background-color: #313244;
        }

        QPushButton#primary {
            background-color: #89b4fa;
            color: #1e1e2e;
        }

        QPushButton#primary:hover {
            background-color: #74c7ec;
        }

        QPushButton#primary:pressed {
            background-color: #89dceb;
        }

        QPushButton#success {
            background-color: #a6e3a1;
            color: #1e1e2e;
        }

        QPushButton#success:hover {
            background-color: #94e2d5;
        }

        QSpinBox {
            background-color: #313244;
            border: 1px solid #45475a;
            border-radius: 5px;
            padding: 8px;
            color: #cdd6f4;
            font-size: 13px;
        }

        QSpinBox:focus {
            border: 1px solid #89b4fa;
        }

        QSpinBox::up-button, QSpinBox::down-button {
            background-color: #45475a;
            border-radius: 3px;
            width: 20px;
        }

        QSpinBox::up-button:hover, QSpinBox::down-button:hover {
            background-color: #585b70;
        }

        QProgressBar {
            background-color: #313244;
            border: none;
            border-radius: 5px;
            height: 12px;
        }

        QProgressBar::chunk {
            background-color: #89b4fa;
            border-radius: 5px;
        }

        QFrame#separator {
            background-color: #45475a;
            max-height: 1px;
        }

        QMessageBox {
            background-color: #2a2a3e;
        }

        QMessageBox QLabel {
            color: #cdd6f4;
        }

        QMessageBox QPushButton {
            min-width: 80px;
        }
        """

    def init_ui(self):
        """Initialize the user interface."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(30, 30, 30, 30)

        # Title
        title_label = QLabel("ABIF File Modifier")
        title_font = QFont()
        title_font.setPointSize(24)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("color: #89b4fa; margin-bottom: 10px;")
        main_layout.addWidget(title_label)

        subtitle_label = QLabel("Modify DNA sequencing data in ABIF (.ab1) files")
        subtitle_label.setAlignment(Qt.AlignCenter)
        subtitle_label.setStyleSheet("color: #a6adc8; font-size: 12px;")
        main_layout.addWidget(subtitle_label)

        # Input File Section
        input_group = QGroupBox("Input File")
        input_layout = QHBoxLayout(input_group)
        input_layout.setSpacing(10)

        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("Select input .ab1 file...")
        self.input_edit.setReadOnly(True)
        input_layout.addWidget(self.input_edit, stretch=1)

        browse_input_btn = QPushButton("Browse...")
        browse_input_btn.clicked.connect(self.browse_input)
        input_layout.addWidget(browse_input_btn)

        main_layout.addWidget(input_group)

        # Output File Section
        output_group = QGroupBox("Output File")
        output_layout = QHBoxLayout(output_group)
        output_layout.setSpacing(10)

        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Select output file location...")
        output_layout.addWidget(self.output_edit, stretch=1)

        browse_output_btn = QPushButton("Browse...")
        browse_output_btn.clicked.connect(self.browse_output)
        output_layout.addWidget(browse_output_btn)

        main_layout.addWidget(output_group)

        # Parameters Section
        param_group = QGroupBox("Parameters")
        param_layout = QHBoxLayout(param_group)
        param_layout.setSpacing(20)

        shift_label = QLabel("C Channel Shift:")
        shift_label.setStyleSheet("font-weight: bold;")
        param_layout.addWidget(shift_label)

        self.shift_spinbox = QSpinBox()
        self.shift_spinbox.setRange(-100, 100)
        self.shift_spinbox.setValue(2)
        self.shift_spinbox.setMaximumWidth(150)
        param_layout.addWidget(self.shift_spinbox)

        param_layout.addStretch()

        info_label = QLabel("Positive values shift right, negative values shift left")
        info_label.setStyleSheet("color: #a6adc8; font-size: 11px;")
        param_layout.addWidget(info_label)

        main_layout.addWidget(param_group)

        # Separator
        separator = QFrame()
        separator.setObjectName("separator")
        main_layout.addWidget(separator)

        # Progress Section
        progress_layout = QVBoxLayout()
        progress_layout.setSpacing(10)

        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("color: #a6adc8; font-size: 12px;")
        progress_layout.addWidget(self.status_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        progress_layout.addWidget(self.progress_bar)

        main_layout.addLayout(progress_layout)

        # Action Buttons
        button_layout = QHBoxLayout()
        button_layout.setSpacing(15)

        self.process_btn = QPushButton("Process File")
        self.process_btn.setObjectName("primary")
        self.process_btn.setMinimumHeight(45)
        self.process_btn.clicked.connect(self.start_processing)
        button_layout.addWidget(self.process_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setMinimumHeight(45)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_processing)
        button_layout.addWidget(self.cancel_btn)

        main_layout.addLayout(button_layout)
        main_layout.addStretch()

    def browse_input(self):
        """Open file dialog to select input file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Input ABIF File",
            "",
            "ABIF Files (*.ab1 *.abi);;All Files (*)"
        )
        if file_path:
            self.input_edit.setText(file_path)
            # Auto-generate output filename
            if not self.output_edit.text():
                input_path = Path(file_path)
                output_path = input_path.parent / f"{input_path.stem}_modified{input_path.suffix}"
                self.output_edit.setText(str(output_path))

    def browse_output(self):
        """Open file dialog to select output file."""
        default_name = "out.ab1"
        if self.input_edit.text():
            input_path = Path(self.input_edit.text())
            default_name = f"{input_path.stem}_modified{input_path.suffix}"

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Select Output File",
            default_name,
            "ABIF Files (*.ab1 *.abi);;All Files (*)"
        )
        if file_path:
            self.output_edit.setText(file_path)

    def start_processing(self):
        """Start processing the ABIF file."""
        input_file = self.input_edit.text().strip()
        output_file = self.output_edit.text().strip()
        shift_value = self.shift_spinbox.value()

        # Validation
        if not input_file:
            QMessageBox.warning(self, "Warning", "Please select an input file!")
            return

        if not output_file:
            QMessageBox.warning(self, "Warning", "Please select an output file!")
            return

        if not os.path.exists(input_file):
            QMessageBox.critical(self, "Error", "Input file does not exist!")
            return

        # Update UI state
        self.process_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Starting processing...")

        # Create and start processing thread
        self.thread = ProcessingThread(input_file, output_file, shift_value)
        self.thread.progress.connect(self.update_progress)
        self.thread.message.connect(self.update_status)
        self.thread.finished.connect(self.processing_finished)
        self.thread.start()

    def update_progress(self, value):
        """Update progress bar."""
        self.progress_bar.setValue(value)

    def update_status(self, message):
        """Update status message."""
        self.status_label.setText(message)

    def cancel_processing(self):
        """Cancel processing."""
        if hasattr(self, 'thread') and self.thread.isRunning():
            self.thread.terminate()
            self.processing_finished(False, "Processing cancelled")

    def processing_finished(self, success, message):
        """Handle processing completion."""
        self.process_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.status_label.setText(message)

        if success:
            QMessageBox.information(self, "Success", message)
        else:
            QMessageBox.critical(self, "Error", message)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
