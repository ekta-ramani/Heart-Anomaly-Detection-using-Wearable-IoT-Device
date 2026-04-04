"""Patient PyQt5 Application - Main entry point."""
import sys
import os
import requests
import json
import numpy as np
from datetime import datetime, timedelta
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget,
    QTableWidget, QTableWidgetItem, QPushButton, QLabel, QLineEdit, QComboBox,
    QMessageBox, QDialog, QFormLayout, QProgressBar, QSpinBox,
    QHeaderView, QStatusBar, QFileDialog, QMenuBar, QMenu, QFrame
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QObject
from PyQt5.QtGui import QColor, QFont, QIcon, QPixmap, QPainter, QPainterPath, QPen
from PyQt5.QtChart import QChart, QChartView, QDateTimeAxis, QValueAxis, QLineSeries
from PyQt5.QtCore import QDateTime

# API Configuration
API_BASE_URL = "http://localhost:5000/api"
REFRESH_INTERVAL = 15000  # 15 seconds
API_TIMEOUT_SECONDS = 10
DEFAULT_DEMO_PATIENT_CODE = "IN013"


def _parse_api_datetime(value):
    """Parse API datetime values robustly across naive/UTC-Z formats."""
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass
    if text.endswith('Z'):
        try:
            return datetime.fromisoformat(text[:-1])
        except ValueError:
            return None
    return None


def _now_compatible_with(dt_value):
    """Return current time with compatible tz-awareness for safe datetime comparisons."""
    if dt_value is not None and getattr(dt_value, 'tzinfo', None) is not None:
        return datetime.now(dt_value.tzinfo)
    return datetime.utcnow()


def _derive_anomaly_type(reading):
    """Derive anomaly subtype when backend field is missing."""
    subtype = (reading.get('anomaly_type') or '').lower()
    if subtype in {'normal', 'tachycardia', 'bradycardia', 'anomaly'}:
        return subtype

    if not reading.get('anomaly_detected'):
        return 'normal'

    bpm = reading.get('heart_rate')
    try:
        bpm_value = float(bpm) if bpm is not None else None
    except (TypeError, ValueError):
        bpm_value = None

    # Subtype is only derived after anomaly is detected.
    if bpm_value is not None and bpm_value > 100:
        return 'tachycardia'
    if bpm_value is not None and bpm_value < 60:
        return 'bradycardia'

    return 'anomaly'


def _display_anomaly_type(reading):
    """User-facing anomaly subtype label."""
    mapping = {
        'normal': 'Normal',
        'tachycardia': 'Tachycardia',
        'bradycardia': 'Bradycardia',
        'anomaly': 'General Anomaly',
    }
    return mapping.get(_derive_anomaly_type(reading), 'General Anomaly')


def _format_bpm_value(value):
    """Render BPM safely for both numeric and string payloads."""
    if value is None:
        return "-"
    try:
        bpm = float(value)
    except (TypeError, ValueError):
        return "-"
    if bpm <= 0:
        return "-"
    return f"{bpm:.0f}"


def _display_hr_source(reading):
    """User-facing heart-rate source label."""
    source = (reading.get('heart_rate_source') or '').lower()
    if source == 'ppg':
        return 'PPG'
    if source == 'ecg':
        return 'ECG'
    if reading.get('ppg'):
        return 'PPG'
    return 'ECG'


def build_app_icon(size=256):
    """Create a crisp built-in ECG logo for app windows and taskbar."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)

    # Card-like rounded background.
    painter.setBrush(QColor("#0E2733"))
    painter.setPen(Qt.NoPen)
    painter.drawRoundedRect(0, 0, size, size, size * 0.22, size * 0.22)

    # Heart shape.
    heart = QPainterPath()
    heart.moveTo(size * 0.50, size * 0.76)
    heart.cubicTo(size * 0.18, size * 0.56, size * 0.20, size * 0.22, size * 0.40, size * 0.24)
    heart.cubicTo(size * 0.48, size * 0.24, size * 0.50, size * 0.30, size * 0.50, size * 0.30)
    heart.cubicTo(size * 0.50, size * 0.30, size * 0.52, size * 0.24, size * 0.60, size * 0.24)
    heart.cubicTo(size * 0.80, size * 0.22, size * 0.82, size * 0.56, size * 0.50, size * 0.76)
    painter.setBrush(QColor("#FF5A6E"))
    painter.drawPath(heart)

    # ECG line overlay.
    pen = QPen(QColor("#F3F9FF"), max(2, int(size * 0.045)), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    painter.setBrush(Qt.NoBrush)
    painter.setPen(pen)
    ecg = QPainterPath()
    ecg.moveTo(size * 0.21, size * 0.50)
    ecg.lineTo(size * 0.36, size * 0.50)
    ecg.lineTo(size * 0.43, size * 0.40)
    ecg.lineTo(size * 0.48, size * 0.62)
    ecg.lineTo(size * 0.56, size * 0.32)
    ecg.lineTo(size * 0.64, size * 0.50)
    ecg.lineTo(size * 0.79, size * 0.50)
    painter.drawPath(ecg)

    painter.end()
    return QIcon(pixmap)


def build_modern_stylesheet():
    """Modern visual styling for patient app."""
    return """
    QMainWindow, QWidget {
        background-color: #0B0A0D;
        color: #F3F1F4;
        font-family: Segoe UI Variable Display, Segoe UI, Arial, sans-serif;
        font-size: 10pt;
    }
    QMenuBar {
        background: #121016;
        color: #F3F1F4;
        border-bottom: 1px solid #2A252E;
        padding: 5px;
    }
    QMenuBar::item:selected {
        background: #2C1D24;
        border-radius: 4px;
    }
    QMenu {
        background: #17141C;
        border: 1px solid #342E3A;
        color: #F3F1F4;
    }
    QStatusBar {
        background: #121016;
        color: #B7B0BC;
        border-top: 1px solid #2A252E;
    }
    QFrame#HeroCard {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #1D1117, stop:1 #3A121B);
        border-radius: 16px;
        border: 1px solid #5D1A24;
        padding: 14px;
    }
    QLabel#HeroTitle {
        color: #FFD7DB;
        font-size: 18pt;
        font-weight: 700;
    }
    QLabel#HeroSubtitle {
        color: #E6B8BF;
        font-size: 10pt;
    }
    QTabWidget::pane {
        border: 1px solid #2E2834;
        border-radius: 10px;
        background: #121016;
        top: -1px;
    }
    QTabBar::tab {
        background: #1A171F;
        color: #B8AFBC;
        border: 1px solid #2E2834;
        border-bottom: none;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        padding: 8px 14px;
        margin-right: 4px;
    }
    QTabBar::tab:selected {
        background: #271A22;
        color: #FFB5BF;
        font-weight: 600;
        border-color: #5D1A24;
    }
    QPushButton {
        background-color: #6F1D2A;
        color: #FFFFFF;
        border: 1px solid #8A2535;
        border-radius: 8px;
        padding: 8px 14px;
        font-weight: 600;
    }
    QPushButton:hover {
        background-color: #8A2535;
    }
    QPushButton:pressed {
        background-color: #531520;
    }
    QLineEdit, QComboBox, QSpinBox {
        background: #15121A;
        color: #F3F1F4;
        border: 1px solid #3B3441;
        border-radius: 8px;
        padding: 6px 8px;
        selection-background-color: #8A2535;
        selection-color: #FFFFFF;
    }
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus {
        border: 1px solid #B02E42;
    }
    QProgressBar {
        border: 1px solid #3B3441;
        border-radius: 8px;
        text-align: center;
        background: #141118;
        color: #F3F1F4;
    }
    QProgressBar::chunk {
        background-color: #8A2535;
        border-radius: 7px;
    }
    QTableWidget {
        background: #141118;
        alternate-background-color: #19151F;
        border: 1px solid #2E2834;
        border-radius: 10px;
        gridline-color: #2A252E;
        selection-background-color: #5A1925;
        selection-color: #FFE9EC;
    }
    QHeaderView::section {
        background: #1B1721;
        color: #D8D1DD;
        border: none;
        border-right: 1px solid #2E2834;
        border-bottom: 1px solid #2E2834;
        padding: 8px;
        font-weight: 600;
    }
    """


class _ApiWorker(QObject):
    """Background worker for network-bound tasks."""
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, task_fn):
        super().__init__()
        self._task_fn = task_fn

    def run(self):
        try:
            self.finished.emit(self._task_fn())
        except Exception as exc:
            self.error.emit(str(exc))


class PatientApp(QMainWindow):
    """Main patient application window."""
    
    def __init__(self, patient_id=None):
        super().__init__()
        self.setWindowTitle("ECG Monitoring - Patient App")
        self.setWindowIcon(build_app_icon())
        self.setGeometry(100, 100, 1200, 700)
        self.setStyleSheet(build_modern_stylesheet())
        
        self.patient_id = patient_id
        self.patient_data = None
        self._refresh_in_progress = False
        self._async_jobs = {}
        
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Create menu bar
        self._create_menu_bar()

        # Hero header
        hero = QFrame()
        hero.setObjectName("HeroCard")
        hero_layout = QVBoxLayout(hero)
        hero_layout.setContentsMargins(18, 14, 18, 14)
        hero_title = QLabel("Personal Cardiac Companion")
        hero_title.setObjectName("HeroTitle")
        hero_subtitle = QLabel("Track your readings, stay on top of alerts, and request reports in seconds.")
        hero_subtitle.setObjectName("HeroSubtitle")
        hero_layout.addWidget(hero_title)
        hero_layout.addWidget(hero_subtitle)
        layout.addWidget(hero)
        
        # Patient selection (if not specified)
        if patient_id is None:
            selection_layout = QHBoxLayout()
            selection_layout.addWidget(QLabel("Select Patient:"))
            self.patient_combo = QComboBox()
            self.patient_combo.currentTextChanged.connect(self._on_patient_selected)
            selection_layout.addWidget(self.patient_combo)
            layout.addLayout(selection_layout)
        
        # Create tabs
        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self._refresh_active_tab)
        layout.addWidget(self.tabs)
        
        # Add patient tabs
        self._create_dashboard_tab()
        self._create_readings_tab()
        self._create_alerts_tab()
        self._create_reports_tab()
        
        # Status bar
        self.statusBar().showMessage("Ready")
        
        # Auto-refresh timer
        self.refresh_timer = QTimer()
        self.refresh_timer.timeout.connect(self._refresh_data)
        self.refresh_timer.start(REFRESH_INTERVAL)

        # Defer startup network calls until UI is painted.
        QTimer.singleShot(0, self._load_patients)

        # Initial data load
        if patient_id:
            self.patient_id = patient_id
            QTimer.singleShot(0, self._refresh_data)

    def _get(self, url):
        """Perform a GET request with a short timeout to keep UI responsive."""
        return requests.get(url, timeout=API_TIMEOUT_SECONDS)

    def _post(self, url, json=None):
        """Perform a POST request with a short timeout to keep UI responsive."""
        return requests.post(url, json=json, timeout=API_TIMEOUT_SECONDS)

    def _run_async(self, key, task_fn, on_success, on_error=None):
        """Run blocking network tasks off the UI thread."""
        if key in self._async_jobs:
            return

        thread = QThread(self)
        worker = _ApiWorker(task_fn)
        worker.moveToThread(thread)

        def cleanup():
            self._async_jobs.pop(key, None)
            thread.quit()
            thread.wait(50)
            worker.deleteLater()
            thread.deleteLater()

        worker.finished.connect(on_success)
        worker.finished.connect(cleanup)

        def _handle_error(message):
            if on_error:
                on_error(message)
            else:
                self.statusBar().showMessage(message)

        worker.error.connect(_handle_error)
        worker.error.connect(cleanup)
        thread.started.connect(worker.run)

        self._async_jobs[key] = (thread, worker)
        thread.start()
    
    def _create_menu_bar(self):
        """Create application menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu('File')
        exit_action = file_menu.addAction('Exit')
        exit_action.triggered.connect(self.close)
        
        # Data menu
        data_menu = menubar.addMenu('Data')
        upload_action = data_menu.addAction('Upload ECG Reading')
        upload_action.triggered.connect(self._show_upload_dialog)
        
        # Help menu
        help_menu = menubar.addMenu('Help')
        about_action = help_menu.addAction('About')
        about_action.triggered.connect(self._show_about)
    
    def _create_dashboard_tab(self):
        """Create main dashboard/overview tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Health status
        self.status_label = QLabel()
        self.status_label.setFont(QFont("Arial", 14, QFont.Bold))
        layout.addWidget(self.status_label)
        
        # Statistics
        stats_layout = QHBoxLayout()
        
        # Latest reading
        latest_frame = QVBoxLayout()
        latest_frame.addWidget(QLabel("Latest Reading"))
        self.latest_reading_label = QLabel("No readings yet")
        latest_frame.addWidget(self.latest_reading_label)
        stats_layout.addLayout(latest_frame)
        
        # Heart rate
        hr_frame = QVBoxLayout()
        hr_frame.addWidget(QLabel("Latest Heart Rate"))
        self.latest_hr_label = QLabel("-")
        self.latest_hr_label.setFont(QFont("Arial", 16, QFont.Bold))
        hr_frame.addWidget(self.latest_hr_label)
        stats_layout.addLayout(hr_frame)
        
        # Anomalies
        anom_frame = QVBoxLayout()
        anom_frame.addWidget(QLabel("Anomalies (7 days)"))
        self.anomalies_label = QLabel("0")
        self.anomalies_label.setFont(QFont("Arial", 16, QFont.Bold))
        anom_frame.addWidget(self.anomalies_label)
        stats_layout.addLayout(anom_frame)
        
        layout.addLayout(stats_layout)
        
        # Quick actions
        action_layout = QHBoxLayout()
        upload_btn = QPushButton("Upload Reading")
        upload_btn.clicked.connect(self._show_upload_dialog)
        action_layout.addWidget(upload_btn)
        
        report_btn = QPushButton("Request Report")
        report_btn.clicked.connect(self._request_report)
        action_layout.addWidget(report_btn)
        
        action_layout.addStretch()
        layout.addLayout(action_layout)
        
        # Information
        info_layout = QVBoxLayout()
        info_layout.addWidget(QLabel("Recent Activity:"))
        self.activity_label = QLabel("No recent activity")
        info_layout.addWidget(self.activity_label)
        layout.addLayout(info_layout)
        
        layout.addStretch()
        self.tabs.addTab(tab, "Dashboard")
    
    def _create_readings_tab(self):
        """Create ECG readings tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Upload button
        upload_layout = QHBoxLayout()
        upload_btn = QPushButton("Upload New Reading")
        upload_btn.clicked.connect(self._show_upload_dialog)
        upload_layout.addWidget(upload_btn)
        
        # Filter
        upload_layout.addWidget(QLabel("Filter by days:"))
        self.readings_days_spin = QSpinBox()
        self.readings_days_spin.setValue(30)
        self.readings_days_spin.setSuffix(" days")
        self.readings_days_spin.setMaximum(365)
        self.readings_days_spin.valueChanged.connect(self._refresh_readings)
        upload_layout.addWidget(self.readings_days_spin)
        
        upload_layout.addStretch()
        layout.addLayout(upload_layout)
        
        # Readings table
        self.readings_table = QTableWidget()
        self.readings_table.setColumnCount(6)
        self.readings_table.setHorizontalHeaderLabels([
            'Date', 'Time', 'Heart Rate', 'Classification', 'Status', 'Details'
        ])
        self.readings_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.readings_table.cellDoubleClicked.connect(self._on_reading_double_click)
        layout.addWidget(self.readings_table)
        
        self.tabs.addTab(tab, "Readings")
    
    def _create_alerts_tab(self):
        """Create alerts tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Filter
        filter_layout = QHBoxLayout()
        filter_layout.addWidget(QLabel("Status:"))
        self.alert_filter_combo = QComboBox()
        self.alert_filter_combo.addItems(['All', 'Unacknowledged'])
        self.alert_filter_combo.currentTextChanged.connect(self._refresh_alerts)
        filter_layout.addWidget(self.alert_filter_combo)
        filter_layout.addStretch()
        layout.addLayout(filter_layout)
        
        # Alerts table
        self.alerts_table = QTableWidget()
        self.alerts_table.setColumnCount(6)
        self.alerts_table.setHorizontalHeaderLabels([
            'Date', 'Type', 'Severity', 'Message', 'Acknowledged', 'Details'
        ])
        self.alerts_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.alerts_table)
        
        self.tabs.addTab(tab, "Alerts")
    
    def _create_reports_tab(self):
        """Create reports tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Generate report section
        gen_layout = QHBoxLayout()
        gen_layout.addWidget(QLabel("Generate Report:"))
        
        self.report_type_combo = QComboBox()
        self.report_type_combo.addItems(['Daily', 'Weekly', 'Monthly'])
        gen_layout.addWidget(self.report_type_combo)
        
        gen_btn = QPushButton("Generate")
        gen_btn.clicked.connect(self._request_report)
        gen_layout.addWidget(gen_btn)
        
        gen_layout.addStretch()
        layout.addLayout(gen_layout)
        
        # Reports table
        self.reports_table = QTableWidget()
        self.reports_table.setColumnCount(6)
        self.reports_table.setHorizontalHeaderLabels([
            'Type', 'Period', 'Readings', 'Anomalies', 'Generated', 'Download'
        ])
        self.reports_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.reports_table)
        
        self.tabs.addTab(tab, "Reports")
    
    def _load_patients(self):
        """Load list of patients."""
        selected_patient_code = None
        if hasattr(self, 'patient_combo'):
            text = self.patient_combo.currentText().strip()
            if text and '(' in text and text.endswith(')'):
                selected_patient_code = text.split('(')[-1].rstrip(')').strip()

        def task():
            response = self._get(f"{API_BASE_URL}/patients")
            if response.status_code != 200:
                return []
            return response.json()

        def on_success(patients):
            # Show newest patients first so freshly generated demo data is visible immediately.
            patients = sorted(
                patients,
                key=lambda p: p.get('updated_at') or p.get('created_at') or '',
                reverse=True,
            )
            self.patients_data = {p['patient_id']: p for p in patients}
            if self.patient_id is None:
                patient_names = [f"{p['name']} ({p['patient_id']})" for p in patients]
                self.patient_combo.clear()
                self.patient_combo.addItems(patient_names)
                if patients:
                    preferred = next((p for p in patients if p.get('patient_id') == DEFAULT_DEMO_PATIENT_CODE), None)
                    chosen = preferred or patients[0]
                    self.patient_id = chosen['id']
                    for i, p in enumerate(patients):
                        if p.get('id') == chosen['id']:
                            self.patient_combo.setCurrentIndex(i)
                            break
                    self._refresh_data()
            elif hasattr(self, 'patient_combo'):
                patient_names = [f"{p['name']} ({p['patient_id']})" for p in patients]
                self.patient_combo.blockSignals(True)
                self.patient_combo.clear()
                self.patient_combo.addItems(patient_names)

                target_code = selected_patient_code
                if target_code is None and self.patient_data:
                    target_code = self.patient_data.get('patient_id')

                index = 0
                if target_code:
                    for i, p in enumerate(patients):
                        if p.get('patient_id') == target_code:
                            index = i
                            break

                if patients:
                    self.patient_combo.setCurrentIndex(index)
                    self.patient_id = patients[index]['id']

                self.patient_combo.blockSignals(False)

        self._run_async("patients", task, on_success, lambda msg: self.statusBar().showMessage(f"Failed to load patients: {msg}"))
    
    def _on_patient_selected(self, text):
        """Handle patient selection."""
        try:
            # Extract patient_id from text
            patient_id_str = text.split('(')[-1].rstrip(')')
            patient = self.patients_data.get(patient_id_str) if hasattr(self, 'patients_data') else None
            if patient:
                self.patient_id = patient['id']
                self._refresh_data()
        except Exception as e:
            pass
    
    def _refresh_data(self):
        """Refresh all data."""
        if not self.patient_id or self._refresh_in_progress:
            return
        self._refresh_in_progress = True
        try:
            if hasattr(self, 'patient_combo'):
                self._load_patients()
            self._load_patient_data()
            self._refresh_active_tab()
        finally:
            self._refresh_in_progress = False

    def _refresh_active_tab(self, index=None):
        """Refresh only currently active tab to keep periodic updates lightweight."""
        if not self.patient_id:
            return
        if index is None:
            index = self.tabs.currentIndex()
        if index == 0 or index == 1:
            self._refresh_readings()
        elif index == 2:
            self._refresh_alerts()
        elif index == 3:
            self._refresh_reports()
    
    def _load_patient_data(self):
        """Load patient information."""
        patient_id = self.patient_id

        def task():
            response = self._get(f"{API_BASE_URL}/patients/{patient_id}")
            if response.status_code != 200:
                return None
            return response.json()

        def on_success(patient):
            if not patient:
                return
            self.patient_data = patient
            self.statusBar().showMessage(f"Patient: {self.patient_data['name']}")

        self._run_async("patient_meta", task, on_success)
    
    def _refresh_readings(self):
        """Refresh readings list."""
        if not self.patient_id:
            return

        patient_id = self.patient_id
        days = self.readings_days_spin.value()

        def task():
            response = self._get(f"{API_BASE_URL}/patients/{patient_id}/readings")
            if response.status_code != 200:
                return []
            readings = response.json()
            filtered = []
            for r in readings:
                ts = _parse_api_datetime(r.get('reading_timestamp'))
                if ts is None:
                    continue
                cutoff = _now_compatible_with(ts) - timedelta(days=days)
                if ts >= cutoff:
                    filtered.append(r)
            return filtered

        def on_success(readings):
            self.readings_table.setRowCount(len(readings))
            for row, reading in enumerate(readings):
                timestamp = _parse_api_datetime(reading.get('reading_timestamp'))
                if timestamp is None:
                    continue
                date_str = timestamp.strftime('%Y-%m-%d')
                time_str = timestamp.strftime('%H:%M:%S')

                self.readings_table.setItem(row, 0, QTableWidgetItem(date_str))
                self.readings_table.setItem(row, 1, QTableWidgetItem(time_str))

                hr = reading.get('heart_rate')
                self.readings_table.setItem(row, 2, QTableWidgetItem(_format_bpm_value(hr)))

                subtype_item = QTableWidgetItem(_display_anomaly_type(reading))
                subtype = _derive_anomaly_type(reading)
                if subtype == 'tachycardia':
                    subtype_item.setBackground(QColor(255, 186, 186))
                elif subtype == 'bradycardia':
                    subtype_item.setBackground(QColor(191, 224, 255))
                elif subtype == 'anomaly':
                    subtype_item.setBackground(QColor(255, 229, 196))
                self.readings_table.setItem(row, 3, subtype_item)

                conf = reading.get('anomaly_confidence')
                conf_text = ""
                try:
                    if conf is not None:
                        conf_text = f" ({float(conf):.2f})"
                except (TypeError, ValueError):
                    conf_text = ""

                anom_item = QTableWidgetItem(("YES" if reading['anomaly_detected'] else "NO") + conf_text)
                if reading['anomaly_detected']:
                    anom_item.setBackground(QColor(255, 200, 200))
                anom_item.setToolTip("Model anomaly decision with confidence")
                self.readings_table.setItem(row, 4, anom_item)

                view_btn = QPushButton("View")
                view_btn.clicked.connect(lambda checked, rid=reading['id']: self._view_reading(rid))
                self.readings_table.setCellWidget(row, 5, view_btn)

            if readings:
                latest = readings[0]
                self.latest_reading_label.setText(latest['reading_timestamp'])
                latest_bpm = _format_bpm_value(latest.get('heart_rate'))
                self.latest_hr_label.setText(f"{latest_bpm} BPM" if latest_bpm != "-" else "-")
                anomalies_count = sum(1 for r in readings if r['anomaly_detected'])
                self.anomalies_label.setText(str(anomalies_count))
            else:
                self.latest_reading_label.setText("-")
                self.latest_hr_label.setText("-")
                self.anomalies_label.setText("0")

        self._run_async("readings", task, on_success)
    
    def _refresh_alerts(self):
        """Refresh alerts list."""
        if not self.patient_id:
            return

        patient_id = self.patient_id
        filter_text = self.alert_filter_combo.currentText()

        def task():
            response = self._get(f"{API_BASE_URL}/patients/{patient_id}/alerts")
            if response.status_code != 200:
                return []
            alerts = response.json()
            if filter_text == 'Unacknowledged':
                alerts = [a for a in alerts if not a['acknowledged']]
            return alerts

        def on_success(alerts):
            self.alerts_table.setRowCount(len(alerts))
            for row, alert in enumerate(alerts):
                timestamp = datetime.fromisoformat(alert['created_at'])
                date_str = timestamp.strftime('%Y-%m-%d %H:%M:%S')

                self.alerts_table.setItem(row, 0, QTableWidgetItem(date_str))
                self.alerts_table.setItem(row, 1, QTableWidgetItem(alert['alert_type']))

                sev_item = QTableWidgetItem(alert['severity'].upper())
                if alert['severity'] in ['critical', 'high']:
                    sev_item.setBackground(QColor(255, 100, 100))
                self.alerts_table.setItem(row, 2, sev_item)

                self.alerts_table.setItem(row, 3, QTableWidgetItem(alert['message'][:50]))

                ack_item = QTableWidgetItem("✓" if alert['acknowledged'] else "Pending")
                self.alerts_table.setItem(row, 4, ack_item)

                if not alert['acknowledged']:
                    ack_btn = QPushButton("Ack")
                    ack_btn.clicked.connect(lambda checked, aid=alert['id']: self._acknowledge_alert(aid))
                    self.alerts_table.setCellWidget(row, 5, ack_btn)

        self._run_async("alerts", task, on_success)
    
    def _refresh_reports(self):
        """Refresh reports list."""
        if not self.patient_id:
            return

        patient_id = self.patient_id

        def task():
            response = self._get(f"{API_BASE_URL}/patients/{patient_id}/reports")
            if response.status_code != 200:
                return []
            reports = response.json()
            reports.sort(key=lambda x: x['generated_at'], reverse=True)
            return reports

        def on_success(reports):
            self.reports_table.setRowCount(len(reports))
            for row, report in enumerate(reports):
                self.reports_table.setItem(row, 0, QTableWidgetItem(report['report_type']))
                period = f"{report['period_start'][:10]} to {report['period_end'][:10]}"
                self.reports_table.setItem(row, 1, QTableWidgetItem(period))
                self.reports_table.setItem(row, 2, QTableWidgetItem(str(report['total_readings'])))
                self.reports_table.setItem(row, 3, QTableWidgetItem(str(report['anomalies_detected'])))
                self.reports_table.setItem(row, 4, QTableWidgetItem(report['generated_at'][:10]))

                down_btn = QPushButton("Download")
                down_btn.clicked.connect(lambda checked, rid=report['id']: self._download_report(rid))
                self.reports_table.setCellWidget(row, 5, down_btn)

        self._run_async("reports", task, on_success)
    
    def _show_upload_dialog(self):
        """Show ECG reading upload dialog."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Upload ECG Reading")
        dialog.setGeometry(300, 300, 400, 300)
        
        layout = QFormLayout()
        
        # File selection
        file_input = QLineEdit()
        file_btn = QPushButton("Browse...")
        file_btn.clicked.connect(lambda: self._browse_file(file_input))
        file_layout = QHBoxLayout()
        file_layout.addWidget(file_input)
        file_layout.addWidget(file_btn)
        layout.addRow("ECG File (CSV):", file_layout)
        
        # Device ID
        device_input = QLineEdit()
        device_input.setText("ESP32-001")
        layout.addRow("Device ID:", device_input)
        
        # Location
        location_input = QLineEdit()
        location_input.setText("Home")
        layout.addRow("Location:", location_input)
        
        # Notes
        notes_input = QLineEdit()
        layout.addRow("Notes:", notes_input)
        
        # Progress
        progress = QProgressBar()
        progress.setVisible(False)
        layout.addRow(progress)
        
        # Buttons
        button_layout = QHBoxLayout()
        upload_btn = QPushButton("Upload")
        cancel_btn = QPushButton("Cancel")
        button_layout.addWidget(upload_btn)
        button_layout.addWidget(cancel_btn)
        layout.addRow(button_layout)
        
        def upload_reading():
            try:
                file_path = file_input.text()
                if not file_path or not os.path.exists(file_path):
                    QMessageBox.warning(dialog, "Error", "Please select a valid file")
                    return
                
                progress.setVisible(True)
                
                # Read ECG data
                ecg_data = np.genfromtxt(file_path, delimiter=',', dtype=float)
                if len(ecg_data.shape) > 1:
                    ecg_data = ecg_data[:, 0]
                
                # Upload
                payload = {
                    'patient_id': self.patient_data.get('patient_id') if self.patient_data else str(self.patient_id),
                    'ecg_data': ecg_data.tolist(),
                    'sampling_rate': 250,
                    'device_id': device_input.text(),
                    'location': location_input.text(),
                    'notes': notes_input.text()
                }
                
                response = self._post(f"{API_BASE_URL}/readings", json=payload)
                progress.setVisible(False)
                
                if response.status_code == 201:
                    result = response.json()
                    hr = result.get('heart_rate')
                    hr_text = f"{hr:.0f} BPM" if isinstance(hr, (int, float)) else "N/A"
                    subtype_text = result.get('anomaly_type', 'normal').replace('_', ' ').title()
                    source_text = (result.get('heart_rate_source') or 'ecg').upper()
                    msg = (
                        "Upload successful!\n\n"
                        f"Classification: {subtype_text}\n"
                        f"Heart Rate: {hr_text} ({source_text} source)"
                    )
                    QMessageBox.information(dialog, "Success", msg)
                    dialog.close()
                    self._refresh_readings()
                else:
                    QMessageBox.warning(dialog, "Error", response.json().get('error', 'Unknown error'))
            except Exception as e:
                progress.setVisible(False)
                QMessageBox.warning(dialog, "Error", f"Upload failed: {str(e)}")
        
        upload_btn.clicked.connect(upload_reading)
        cancel_btn.clicked.connect(dialog.close)
        
        dialog.setLayout(layout)
        dialog.exec_()
    
    def _browse_file(self, input_widget):
        """Browse for file."""
        file_path, _ = QFileDialog.getOpenFileName(self, "Select ECG File", "", "CSV Files (*.csv)")
        if file_path:
            input_widget.setText(file_path)
    
    def _view_reading(self, reading_id):
        """View reading details."""
        try:
            response = self._get(f"{API_BASE_URL}/readings/{reading_id}")
            if response.status_code == 200:
                reading = response.json()
                
                msg = f"""
Reading Details:

Date/Time: {reading['reading_timestamp']}
Heart Rate: {reading.get('heart_rate', 'N/A')}
Anomaly: {'YES' if reading['anomaly_detected'] else 'NO'}
Classification: {_display_anomaly_type(reading)}
Device: {reading.get('device_id', 'N/A')}
Location: {reading.get('location', 'N/A')}
Notes: {reading.get('notes', 'N/A')}
                """

                if reading.get('ppg'):
                    ppg = reading['ppg']
                    msg += (
                        "\nPPG Details:\n"
                        f"- Source: {ppg.get('source', 'N/A')}\n"
                        f"- Estimated BPM: {ppg.get('bpm_estimated', 'N/A')}\n"
                        f"- Sampling Rate: {ppg.get('sampling_rate', 'N/A')} Hz"
                    )
                
                QMessageBox.information(self, "Reading Details", msg)
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to load reading: {str(e)}")

    def _on_reading_double_click(self, row, column):
        """Open the selected reading details when a row is double-clicked."""
        reading_button = self.readings_table.cellWidget(row, 5)
        if reading_button is None:
            return
        reading_button.click()
    
    def _acknowledge_alert(self, alert_id):
        """Acknowledge an alert."""
        try:
            payload = {'acknowledged_by': self.patient_data['name'] if self.patient_data else 'Patient'}
            response = self._post(
                f"{API_BASE_URL}/alerts/{alert_id}/acknowledge",
                json=payload
            )
            if response.status_code == 200:
                self._refresh_alerts()
        except Exception as e:
            pass
    
    def _request_report(self):
        """Request a report."""
        try:
            if not self.patient_id:
                return
            
            report_type = self.report_type_combo.currentText().lower()
            payload = {
                'report_type': report_type,
                'send_email': False
            }
            
            response = self._post(
                f"{API_BASE_URL}/patients/{self.patient_id}/reports",
                json=payload
            )
            
            if response.status_code == 201:
                QMessageBox.information(self, "Success", "Report generated successfully!")
                self._refresh_reports()
            else:
                QMessageBox.warning(self, "Error", response.json().get('error', 'Unknown error'))
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to generate report: {str(e)}")
    
    def _download_report(self, report_id):
        """Download a report from the backend as a PDF file."""
        try:
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Report",
                f"report_{report_id}.pdf",
                "PDF Files (*.pdf)"
            )
            if not file_path:
                return

            response = self._get(f"{API_BASE_URL}/reports/{report_id}/download")
            if response.status_code != 200:
                QMessageBox.warning(self, "Error", response.json().get('error', 'Failed to download report'))
                return

            with open(file_path, 'wb') as handle:
                handle.write(response.content)

            QMessageBox.information(self, "Download", f"Report saved to:\n{file_path}")
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to download report: {str(e)}")
    
    def _show_about(self):
        """Show about dialog."""
        QMessageBox.information(
            self, "About",
            "ECG Monitoring System - Patient App\n\n"
            "Monitor your cardiac health with AI-powered anomaly detection.\n\n"
            "Version 1.0"
        )
    
    def closeEvent(self, event):
        """Handle window close event."""
        self.refresh_timer.stop()
        event.accept()


def main():
    """Main entry point."""
    app = QApplication(sys.argv)
    app.setWindowIcon(build_app_icon())
    window = PatientApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
