"""Admin PyQt5 Application - Main entry point."""
import sys
import os
import requests
import json
from datetime import datetime, timedelta
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget,
    QTableWidget, QTableWidgetItem, QPushButton, QLabel, QLineEdit, QComboBox,
    QMessageBox, QDialog, QFormLayout, QCheckBox, QTextEdit, QSpinBox,
    QDateEdit, QHeaderView, QStatusBar, QMenuBar, QMenu, QFrame, QFileDialog
)
from PyQt5.QtCore import Qt, QDate, QTimer, pyqtSignal, QThread, QObject
from PyQt5.QtGui import QColor, QFont, QIcon, QPixmap, QPainter, QPainterPath, QPen
from PyQt5.QtChart import QChart, QChartView, QDateTimeAxis, QValueAxis, QLineSeries
from PyQt5.QtCore import QDateTime

# API Configuration
API_BASE_URL = "http://localhost:5000/api"
REFRESH_INTERVAL = 12000  # 12 seconds
API_TIMEOUT_SECONDS = 1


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


def _display_alert_type(raw_type):
    """Normalize alert type labels for the UI."""
    mapping = {
        'tachycardia': 'Tachycardia',
        'bradycardia': 'Bradycardia',
        'anomaly': 'General Anomaly',
    }
    return mapping.get((raw_type or '').lower(), (raw_type or 'Anomaly').replace('_', ' ').title())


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
    """Modern visual styling for admin dashboard."""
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
    QLineEdit, QComboBox, QSpinBox, QDateEdit, QTextEdit {
        background: #15121A;
        color: #F3F1F4;
        border: 1px solid #3B3441;
        border-radius: 8px;
        padding: 6px 8px;
        selection-background-color: #8A2535;
        selection-color: #FFFFFF;
    }
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDateEdit:focus, QTextEdit:focus {
        border: 1px solid #B02E42;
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


class AdminDashboard(QMainWindow):
    """Main admin dashboard window."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ECG Monitoring - Admin Dashboard")
        self.setWindowIcon(build_app_icon())
        self.setGeometry(100, 100, 1400, 800)
        self.setStyleSheet(build_modern_stylesheet())
        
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
        hero_title = QLabel("Cardiac Control Center")
        hero_title.setObjectName("HeroTitle")
        hero_subtitle = QLabel("Monitor all patients, triage alerts, and generate reports from one place.")
        hero_subtitle.setObjectName("HeroSubtitle")
        hero_layout.addWidget(hero_title)
        hero_layout.addWidget(hero_subtitle)
        layout.addWidget(hero)
        
        # Create tabs
        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self._refresh_active_tab)
        layout.addWidget(self.tabs)

        self._refresh_in_progress = False
        self._last_heavy_refresh = {"alerts": datetime.min, "reports": datetime.min}
        self._async_jobs = {}
        
        # Add dashboard tabs
        self._create_patients_tab()
        self._create_alerts_tab()
        self._create_reports_tab()
        self._create_settings_tab()
        
        # Status bar
        self.statusBar().showMessage("Ready")
        
        # Auto-refresh timer
        self.refresh_timer = QTimer()
        self.refresh_timer.timeout.connect(self._refresh_data)
        self.refresh_timer.start(REFRESH_INTERVAL)

        # Defer first load to avoid blocking the initial window paint.
        QTimer.singleShot(0, self._refresh_data)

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

    def _get(self, url):
        """Perform a GET request with a short timeout to keep UI responsive."""
        return requests.get(url, timeout=API_TIMEOUT_SECONDS)

    def _post(self, url, json=None):
        """Perform a POST request with a short timeout to keep UI responsive."""
        return requests.post(url, json=json, timeout=API_TIMEOUT_SECONDS)
    
    def _create_menu_bar(self):
        """Create application menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu('File')
        exit_action = file_menu.addAction('Exit')
        exit_action.triggered.connect(self.close)
        
        # Patient menu
        patient_menu = menubar.addMenu('Patient')
        add_patient = patient_menu.addAction('Add New Patient')
        add_patient.triggered.connect(self._show_add_patient_dialog)
        
        # Help menu
        help_menu = menubar.addMenu('Help')
        about_action = help_menu.addAction('About')
        about_action.triggered.connect(self._show_about)
    
    def _create_patients_tab(self):
        """Create patients management tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Header
        header_layout = QHBoxLayout()
        header_layout.addWidget(QLabel("Patients Database"))
        add_btn = QPushButton("Add Patient")
        add_btn.clicked.connect(self._show_add_patient_dialog)
        header_layout.addWidget(add_btn)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._refresh_patients)
        header_layout.addWidget(refresh_btn)
        header_layout.addStretch()
        layout.addLayout(header_layout)
        
        # Patients table
        self.patients_table = QTableWidget()
        self.patients_table.setColumnCount(7)
        self.patients_table.setHorizontalHeaderLabels([
            'ID', 'Patient ID', 'Name', 'Age', 'Email', 'Phone', 'Actions'
        ])
        self.patients_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.patients_table.doubleClicked.connect(self._on_patient_double_click)
        layout.addWidget(self.patients_table)
        
        self.tabs.addTab(tab, "Patients")
    
    def _create_alerts_tab(self):
        """Create alerts monitoring tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Filter section
        filter_layout = QHBoxLayout()
        filter_layout.addWidget(QLabel("Filter:"))
        
        self.alert_status_combo = QComboBox()
        self.alert_status_combo.addItems(['All', 'Unacknowledged', 'High Severity'])
        self.alert_status_combo.currentTextChanged.connect(self._refresh_alerts)
        filter_layout.addWidget(self.alert_status_combo)
        
        filter_layout.addStretch()
        layout.addLayout(filter_layout)
        
        # Alerts table
        self.alerts_table = QTableWidget()
        self.alerts_table.setColumnCount(8)
        self.alerts_table.setHorizontalHeaderLabels([
            'Alert ID', 'Patient', 'Classification', 'Severity', 'Message', 'Time', 'Status', 'Actions'
        ])
        self.alerts_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.alerts_table)
        
        self.tabs.addTab(tab, "Alerts")
    
    def _create_reports_tab(self):
        """Create reports generation tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Report generation section
        gen_layout = QHBoxLayout()
        gen_layout.addWidget(QLabel("Generate Report:"))
        
        self.report_patient_combo = QComboBox()
        gen_layout.addWidget(self.report_patient_combo)
        
        self.report_type_combo = QComboBox()
        self.report_type_combo.addItems(['Daily', 'Weekly', 'Monthly', 'Manual'])
        gen_layout.addWidget(self.report_type_combo)
        
        gen_btn = QPushButton("Generate Report")
        gen_btn.clicked.connect(self._generate_report)
        gen_layout.addWidget(gen_btn)
        
        gen_layout.addStretch()
        layout.addLayout(gen_layout)
        
        # Reports table
        self.reports_table = QTableWidget()
        self.reports_table.setColumnCount(8)
        self.reports_table.setHorizontalHeaderLabels([
            'Report ID', 'Patient', 'Type', 'Period', 'Readings', 'Anomalies', 'Generated', 'Download'
        ])
        self.reports_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.reports_table)
        
        self.tabs.addTab(tab, "Reports")
    
    def _create_settings_tab(self):
        """Create settings tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # API Settings
        api_group = QVBoxLayout()
        api_group.addWidget(QLabel("API Settings"))
        
        api_layout = QFormLayout()
        self.api_url_input = QLineEdit(API_BASE_URL)
        api_layout.addRow("API URL:", self.api_url_input)
        
        self.refresh_interval_spin = QSpinBox()
        self.refresh_interval_spin.setValue(5)
        self.refresh_interval_spin.setSuffix(" seconds")
        api_layout.addRow("Refresh Interval:", self.refresh_interval_spin)
        
        api_group.addLayout(api_layout)
        layout.addLayout(api_group)
        
        # Email Settings
        email_group = QVBoxLayout()
        email_group.addWidget(QLabel("Email Notifications"))
        
        email_layout = QFormLayout()
        self.email_enabled_check = QCheckBox("Enable Email Alerts")
        self.email_enabled_check.setChecked(True)
        email_layout.addRow(self.email_enabled_check)
        
        self.email_address_input = QLineEdit()
        email_layout.addRow("Admin Email:", self.email_address_input)
        
        email_group.addLayout(email_layout)
        layout.addLayout(email_group)
        
        # Model Settings
        model_group = QVBoxLayout()
        model_group.addWidget(QLabel("Model Configuration"))
        
        model_layout = QFormLayout()
        self.model_combo = QComboBox()
        model_layout.addRow("Active Model:", self.model_combo)
        
        self.threshold_spin = QSpinBox()
        self.threshold_spin.setValue(70)
        self.threshold_spin.setSuffix("%")
        model_layout.addRow("Anomaly Threshold:", self.threshold_spin)
        
        model_group.addLayout(model_layout)
        layout.addLayout(model_group)
        
        # Save button
        save_btn = QPushButton("Save Settings")
        save_btn.clicked.connect(self._save_settings)
        layout.addWidget(save_btn)
        
        layout.addStretch()
        self.tabs.addTab(tab, "Settings")
    
    def _refresh_data(self):
        """Refresh all data from API."""
        if self._refresh_in_progress:
            return
        self._refresh_in_progress = True
        try:
            # Keep timer refresh lightweight; avoid loading all expensive tables each cycle.
            self._refresh_patients()
            self._refresh_patient_combo()
            self._refresh_active_tab()
        except Exception as e:
            self.statusBar().showMessage(f"Error: {str(e)}")
        finally:
            self._refresh_in_progress = False

    def _refresh_active_tab(self, index=None):
        """Refresh only the currently visible heavy tab to keep UI responsive."""
        if index is None:
            index = self.tabs.currentIndex()
        now = datetime.utcnow()
        if index == 1:
            if (now - self._last_heavy_refresh["alerts"]).total_seconds() >= 20:
                self._refresh_alerts()
                self._last_heavy_refresh["alerts"] = now
        elif index == 2:
            if (now - self._last_heavy_refresh["reports"]).total_seconds() >= 20:
                self._refresh_reports()
                self._last_heavy_refresh["reports"] = now
    
    def _refresh_patients(self):
        """Refresh patients list."""
        base_url = self.api_url_input.text()

        def task():
            response = self._get(f"{base_url}/patients")
            if response.status_code != 200:
                return []
            return response.json()

        def on_success(patients):
            self.patients_table.setRowCount(len(patients))
            for row, patient in enumerate(patients):
                self.patients_table.setItem(row, 0, QTableWidgetItem(str(patient['id'])))
                self.patients_table.setItem(row, 1, QTableWidgetItem(patient['patient_id']))
                self.patients_table.setItem(row, 2, QTableWidgetItem(patient['name']))
                self.patients_table.setItem(row, 3, QTableWidgetItem(str(patient['age'] or '-')))
                self.patients_table.setItem(row, 4, QTableWidgetItem(patient['email']))
                self.patients_table.setItem(row, 5, QTableWidgetItem(patient['phone'] or '-'))

                actions_widget = QWidget()
                actions_layout = QHBoxLayout(actions_widget)
                view_btn = QPushButton("View")
                view_btn.clicked.connect(lambda checked, p_id=patient['id']: self._view_patient(p_id))
                actions_layout.addWidget(view_btn)
                self.patients_table.setCellWidget(row, 6, actions_widget)

            # Keep report-patient dropdown in sync from same payload.
            patient_names = [f"{p['name']} ({p['patient_id']})" for p in patients]
            self.report_patient_combo.clear()
            self.report_patient_combo.addItems(patient_names)

        self._run_async("patients", task, on_success, lambda msg: self.statusBar().showMessage(f"API offline or slow: {msg}"))
    
    def _refresh_alerts(self):
        """Refresh alerts list."""
        base_url = self.api_url_input.text()
        filter_type = self.alert_status_combo.currentText()

        def task():
            response = self._get(f"{base_url}/patients")
            if response.status_code != 200:
                return []
            patients = response.json()
            all_alerts = []
            for patient in patients:
                alert_response = self._get(f"{base_url}/patients/{patient['id']}/alerts")
                if alert_response.status_code == 200:
                    for alert in alert_response.json():
                        alert['patient_name'] = patient['name']
                        all_alerts.append(alert)
            return all_alerts

        def on_success(all_alerts):
            if filter_type == 'Unacknowledged':
                all_alerts = [a for a in all_alerts if not a['acknowledged']]
            elif filter_type == 'High Severity':
                all_alerts = [a for a in all_alerts if a['severity'] in ['high', 'critical']]

            all_alerts.sort(key=lambda x: x['created_at'], reverse=True)

            self.alerts_table.setRowCount(len(all_alerts))
            for row, alert in enumerate(all_alerts):
                self.alerts_table.setItem(row, 0, QTableWidgetItem(str(alert['id'])))
                self.alerts_table.setItem(row, 1, QTableWidgetItem(alert.get('patient_name', '')))

                alert_type = (alert.get('alert_type') or '').lower()
                type_item = QTableWidgetItem(_display_alert_type(alert.get('alert_type')))
                if alert_type == 'tachycardia':
                    type_item.setBackground(QColor(255, 186, 186))
                elif alert_type == 'bradycardia':
                    type_item.setBackground(QColor(191, 224, 255))
                elif alert_type == 'anomaly':
                    type_item.setBackground(QColor(255, 229, 196))
                self.alerts_table.setItem(row, 2, type_item)

                self.alerts_table.setItem(row, 3, QTableWidgetItem(alert['severity']))
                self.alerts_table.setItem(row, 4, QTableWidgetItem(alert['message'][:50]))
                self.alerts_table.setItem(row, 5, QTableWidgetItem(alert['created_at'][:19]))

                status = "✓ Ack" if alert['acknowledged'] else "Pending"
                status_item = QTableWidgetItem(status)
                if not alert['acknowledged']:
                    status_item.setBackground(QColor(255, 200, 200))
                self.alerts_table.setItem(row, 6, status_item)

                if not alert['acknowledged']:
                    ack_btn = QPushButton("Acknowledge")
                    ack_btn.clicked.connect(lambda checked, a_id=alert['id']: self._acknowledge_alert(a_id))
                    self.alerts_table.setCellWidget(row, 7, ack_btn)

        self._run_async("alerts", task, on_success, lambda msg: self.statusBar().showMessage(f"Failed to refresh alerts: {msg}"))
    
    def _refresh_reports(self):
        """Refresh reports list."""
        base_url = self.api_url_input.text()

        def task():
            response = self._get(f"{base_url}/patients")
            if response.status_code != 200:
                return []
            patients = response.json()
            all_reports = []
            for patient in patients:
                report_response = self._get(f"{base_url}/patients/{patient['id']}/reports")
                if report_response.status_code == 200:
                    for report in report_response.json():
                        report['patient_name'] = patient['name']
                        all_reports.append(report)
            return all_reports

        def on_success(all_reports):
            all_reports.sort(key=lambda x: x['generated_at'], reverse=True)

            self.reports_table.setRowCount(len(all_reports))
            for row, report in enumerate(all_reports):
                self.reports_table.setItem(row, 0, QTableWidgetItem(str(report['id'])))
                self.reports_table.setItem(row, 1, QTableWidgetItem(report.get('patient_name', '')))
                self.reports_table.setItem(row, 2, QTableWidgetItem(report['report_type']))
                period = f"{report['period_start'][:10]} to {report['period_end'][:10]}"
                self.reports_table.setItem(row, 3, QTableWidgetItem(period))
                self.reports_table.setItem(row, 4, QTableWidgetItem(str(report['total_readings'])))
                self.reports_table.setItem(row, 5, QTableWidgetItem(str(report['anomalies_detected'])))
                self.reports_table.setItem(row, 6, QTableWidgetItem(report['generated_at'][:10]))

                download_btn = QPushButton("Download")
                download_btn.clicked.connect(lambda checked, report_id=report['id']: self._download_report(report_id))
                self.reports_table.setCellWidget(row, 7, download_btn)

        self._run_async("reports", task, on_success, lambda msg: self.statusBar().showMessage(f"Failed to refresh reports: {msg}"))
    
    def _refresh_patient_combo(self):
        """Refresh patient combo boxes."""
        # Patient combo is updated from _refresh_patients to avoid duplicate network calls.
        return
    
    def _show_add_patient_dialog(self):
        """Show dialog to add new patient."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Add New Patient")
        dialog.setGeometry(300, 300, 400, 400)
        
        layout = QFormLayout()
        
        patient_id_input = QLineEdit()
        layout.addRow("Patient ID:", patient_id_input)
        
        name_input = QLineEdit()
        layout.addRow("Name:", name_input)
        
        age_spin = QSpinBox()
        age_spin.setMaximum(150)
        layout.addRow("Age:", age_spin)
        
        gender_combo = QComboBox()
        gender_combo.addItems(['', 'Male', 'Female', 'Other'])
        layout.addRow("Gender:", gender_combo)
        
        email_input = QLineEdit()
        layout.addRow("Email:", email_input)
        
        phone_input = QLineEdit()
        layout.addRow("Phone:", phone_input)
        
        # Buttons
        button_layout = QHBoxLayout()
        create_btn = QPushButton("Create")
        cancel_btn = QPushButton("Cancel")
        button_layout.addWidget(create_btn)
        button_layout.addWidget(cancel_btn)
        layout.addRow(button_layout)
        
        def create_patient():
            try:
                payload = {
                    'patient_id': patient_id_input.text(),
                    'name': name_input.text(),
                    'age': age_spin.value(),
                    'gender': gender_combo.currentText(),
                    'email': email_input.text(),
                    'phone': phone_input.text()
                }
                
                response = self._post(f"{self.api_url_input.text()}/patients", json=payload)
                if response.status_code == 201:
                    QMessageBox.information(self, "Success", "Patient created successfully")
                    dialog.close()
                    self._refresh_patients()
                else:
                    QMessageBox.warning(self, "Error", response.json().get('error', 'Unknown error'))
            except Exception as e:
                QMessageBox.warning(self, "Error", f"Failed to create patient: {str(e)}")
        
        create_btn.clicked.connect(create_patient)
        cancel_btn.clicked.connect(dialog.close)
        
        dialog.setLayout(layout)
        dialog.exec_()
    
    def _view_patient(self, patient_id):
        """View patient details."""
        try:
            response = self._get(f"{self.api_url_input.text()}/patients/{patient_id}")
            if response.status_code == 200:
                patient = response.json()
                
                # Get patient readings
                readings_response = self._get(
                    f"{self.api_url_input.text()}/patients/{patient_id}/readings"
                )
                
                # Get patient alerts
                alerts_response = self._get(
                    f"{self.api_url_input.text()}/patients/{patient_id}/alerts"
                )
                
                readings = readings_response.json() if readings_response.status_code == 200 else []
                alerts = alerts_response.json() if alerts_response.status_code == 200 else []
                tachy_count = sum(1 for r in readings if _derive_anomaly_type(r) == 'tachycardia')
                brady_count = sum(1 for r in readings if _derive_anomaly_type(r) == 'bradycardia')
                general_anomaly_count = sum(1 for r in readings if _derive_anomaly_type(r) == 'anomaly')
                
                # Create detail window
                detail_dialog = QDialog(self)
                detail_dialog.setWindowTitle(f"Patient: {patient['name']}")
                detail_dialog.setGeometry(100, 100, 800, 600)
                
                layout = QVBoxLayout()
                
                # Patient info
                info_text = f"""
Patient ID: {patient['patient_id']}
Name: {patient['name']}
Age: {patient['age']}
Gender: {patient['gender']}
Email: {patient['email']}
Phone: {patient['phone']}

Statistics:
- Total Readings: {len(readings)}
- Anomalies Detected: {sum(1 for r in readings if r['anomaly_detected'])}
- Tachycardia Events: {tachy_count}
- Bradycardia Events: {brady_count}
- General Rhythm Anomalies: {general_anomaly_count}
- Unacknowledged Alerts: {sum(1 for a in alerts if not a['acknowledged'])}
                """
                
                info_label = QLabel(info_text)
                layout.addWidget(info_label)
                
                close_btn = QPushButton("Close")
                close_btn.clicked.connect(detail_dialog.close)
                layout.addWidget(close_btn)
                
                detail_dialog.setLayout(layout)
                detail_dialog.exec_()
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to retrieve patient: {str(e)}")
    
    def _acknowledge_alert(self, alert_id):
        """Acknowledge an alert."""
        try:
            payload = {'acknowledged_by': 'Admin'}
            response = self._post(
                f"{self.api_url_input.text()}/alerts/{alert_id}/acknowledge",
                json=payload
            )
            if response.status_code == 200:
                self._refresh_alerts()
            else:
                QMessageBox.warning(self, "Error", "Failed to acknowledge alert")
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Error acknowledging alert: {str(e)}")
    
    def _generate_report(self):
        """Generate a report."""
        try:
            # Extract patient ID from combo box
            patients_response = self._get(f"{self.api_url_input.text()}/patients")
            if patients_response.status_code != 200:
                return
            
            patients = patients_response.json()
            selected_text = self.report_patient_combo.currentText()
            patient_id = None
            
            for patient in patients:
                if f"{patient['name']} ({patient['patient_id']})" == selected_text:
                    patient_id = patient['id']
                    break
            
            if patient_id is None:
                QMessageBox.warning(self, "Error", "Please select a patient")
                return
            
            report_type = self.report_type_combo.currentText().lower()
            
            payload = {
                'report_type': report_type,
                'send_email': False
            }
            
            response = self._post(
                f"{self.api_url_input.text()}/patients/{patient_id}/reports",
                json=payload
            )
            
            if response.status_code == 201:
                report = response.json()
                QMessageBox.information(
                    self, "Success",
                    f"Report generated successfully!\n\nAnomalies: {report['anomalies_detected']}\nReadings: {report['total_readings']}"
                )
                self._refresh_reports()
            else:
                QMessageBox.warning(self, "Error", response.json().get('error', 'Unknown error'))
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to generate report: {str(e)}")
    
    def _save_settings(self):
        """Save settings."""
        # Update API URL
        global API_BASE_URL
        API_BASE_URL = self.api_url_input.text()
        self.refresh_timer.setInterval(self.refresh_interval_spin.value() * 1000)
        QMessageBox.information(self, "Success", "Settings saved")

    def _download_report(self, report_id):
        """Download a report PDF from the backend and save it locally."""
        try:
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Report",
                f"report_{report_id}.pdf",
                "PDF Files (*.pdf)"
            )
            if not file_path:
                return

            response = self._get(f"{self.api_url_input.text()}/reports/{report_id}/download")
            if response.status_code != 200:
                try:
                    error_message = response.json().get('error', 'Failed to download report')
                except Exception:
                    error_message = 'Failed to download report'
                QMessageBox.warning(self, "Error", error_message)
                return

            with open(file_path, 'wb') as handle:
                handle.write(response.content)

            QMessageBox.information(self, "Download", f"Report saved to:\n{file_path}")
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to download report: {str(e)}")
    
    def _on_patient_double_click(self, index):
        """Handle patient table double click."""
        patient_id = int(self.patients_table.item(index.row(), 0).text())
        self._view_patient(patient_id)
    
    def _show_about(self):
        """Show about dialog."""
        QMessageBox.information(
            self, "About",
            "ECG Monitoring System - Admin Dashboard\n\n"
            "Monitor patients' cardiac health with AI-powered anomaly detection.\n\n"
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
    window = AdminDashboard()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
