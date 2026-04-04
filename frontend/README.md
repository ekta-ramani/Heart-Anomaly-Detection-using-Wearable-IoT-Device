# ECG Monitoring System - Frontend

A complete frontend system for cardiac anomaly detection with two separate applications:
- **Admin Dashboard** - Monitor all patients, manage alerts, generate reports
- **Patient App** - View personal health data, upload readings, receive alerts

## System Architecture

```
Frontend System
├── Backend (Flask API)
│   ├── Patient Management
│   ├── ECG Reading Processing & Predictions
│   ├── Alert Management
│   ├── Report Generation
│   └── Email Notifications
├── Admin App (PyQt5 .exe)
│   ├── Patient Dashboard
│   ├── Alert Monitoring
│   ├── Report Management
│   └── System Settings
└── Patient App (PyQt5 .exe)
    ├── Health Dashboard
    ├── ECG Upload & History
    ├── Alert Notifications
    └── Report Downloads
```

## Features

### Admin Dashboard
- **Patient Management**: View all patients, add new patients, manage profiles
- **Alert Monitoring**: Real-time anomaly alerts with severity levels
- **Report Generation**: Create daily/weekly/monthly health reports
- **Email Alerts**: Automatic email notifications for critical events
- **Model Management**: Switch between different ML models, adjust thresholds

### Patient App
- **Personal Dashboard**: View latest readings and health status
- **ECG Upload**: Submit new ECG readings for analysis
- **Reading History**: Browse past readings with anomaly results
- **Alert Center**: View and acknowledge system alerts
- **Health Reports**: Request and download personalized health reports

## Installation

### 1. Backend Setup

```bash
cd frontend/backend
pip install -r requirements.txt
```

### 2. Admin App Setup

```bash
cd frontend/admin_app
pip install -r requirements.txt
```

### 3. Patient App Setup

```bash
cd frontend/patient_app
pip install -r requirements.txt
```

## Configuration

### Backend Configuration

Edit `frontend/backend/config.py` for:
- Database location
- Email settings (MAIL_SERVER, MAIL_USERNAME, MAIL_PASSWORD)
- Model directory path
- Alert thresholds
- API port and host

### Environment Variables

```bash
# Optional - override defaults in config.py
export FLASK_ENV=development
export DATABASE_URL=sqlite:///ecg_monitor.db
export MAIL_USERNAME=your_email@gmail.com
export MAIL_PASSWORD=your_app_password
```

## Running the System

### Step 1: Start Backend API

```bash
cd frontend/backend
python app.py
```

The API will start on `http://localhost:5000`

Check health: `http://localhost:5000/api/health`

### Step 2: Start Admin Dashboard

```bash
cd frontend/admin_app
python admin_dashboard.py
```

### Step 3: Start Patient App

```bash
cd frontend/patient_app
python patient_app.py
```

## Database Schema

### Patients Table
- `id` - Primary key
- `patient_id` - Unique patient identifier
- `name` - Full name
- `age`, `gender` - Demographics
- `email`, `phone` - Contact information
- `medical_history` - Patient history
- `emergency_contact` - Emergency contact

### ECG Readings Table
- `id` - Primary key
- `patient_id` - Foreign key to patients
- `reading_timestamp` - When reading was taken
- `ecg_data` - Raw ECG values (JSON array)
- `anomaly_detected` - Boolean flag
- `anomaly_confidence` - 0-1 confidence score
- `heart_rate` - Estimated BPM
- `model_used` - Which ML model made prediction
- `device_id` - Hardware device identifier

### Alerts Table
- `id` - Primary key
- `patient_id` - Foreign key to patients
- `reading_id` - Associated reading (optional)
- `alert_type` - Type of alert (anomaly, high_hr, etc.)
- `severity` - low, medium, high, critical
- `message` - Alert message
- `email_sent` - Boolean flag
- `app_notification_sent` - Boolean flag
- `acknowledged` - Whether admin/patient acknowledged
- `created_at`, `updated_at` - Timestamps

### Reports Table
- `id` - Primary key
- `patient_id` - Foreign key to patients
- `report_type` - daily, weekly, monthly, manual
- `period_start`, `period_end` - Time range
- `total_readings` - Reading count
- `anomalies_detected` - Count of anomalies
- `average_heart_rate` - Mean HR
- `summary` - Report summary text
- `generated_at` - Creation timestamp

## API Endpoints

### Patient Management
- `POST /api/patients` - Create patient
- `GET /api/patients` - List all patients
- `GET /api/patients/<id>` - Get patient details
- `PUT /api/patients/<id>` - Update patient

### ECG Readings
- `POST /api/readings` - Upload new reading (triggers prediction)
- `GET /api/patients/<id>/readings` - Get patient's readings
- `GET /api/readings/<id>` - Get reading details

### Alerts
- `GET /api/patients/<id>/alerts` - Get patient's alerts
- `POST /api/alerts/<id>/acknowledge` - Acknowledge alert

### Reports
- `POST /api/patients/<id>/reports` - Generate report
- `GET /api/patients/<id>/reports` - Get patient's reports

### Models
- `GET /api/models` - List available models
- `POST /api/models/<name>/select` - Select model to use

### Health
- `GET /api/health` - API health check

### Email Diagnostics
- `GET /api/email/status` - Validate email config
- `GET /api/email/status?verify=true` - Validate config + SMTP login probe
- `POST /api/email/test` - Send test email (`{"recipient":"..."}`)

## Email Configuration (Gmail)

For sending email alerts via Gmail:

1. Enable 2-Factor Authentication on Gmail account
2. Generate App Password: https://myaccount.google.com/apppasswords
3. Set environment variables:
   ```bash
   export MAIL_USERNAME=your_email@gmail.com
   export MAIL_PASSWORD=your_16_char_app_password
    export MAIL_DEFAULT_SENDER=alerts@your-domain.com
   ```
4. Optional JSON config file:
    - Copy `frontend/backend/config.smtp.example.json` to `frontend/backend/config.json`
    - Fill real SMTP credentials
5. Verify from API before demo/deploy:
    - `GET /api/email/status?verify=true`
    - `POST /api/email/test`

## Regression Smoke Test

Run end-to-end regression checks (API + report + UI launch):

```bash
python regression_smoke.py
```

Optional live email delivery check:

```bash
export SMTP_TEST_TO=your_test_inbox@domain.com
python regression_smoke.py
```

## Realistic Demo Simulation

Use `demo_hardware_simulator.py` from project root to simulate hardware behavior without exposing that data is simulated.

What it does:
- Runs tiny edge inference first (TFLite/Keras) before cloud upload.
- Returns edge decisions even if cloud is unavailable.
- Queues payloads offline and auto-syncs when cloud returns.
- Sends data through the same backend pipeline as hardware (`/api/readings`).
- Supports continuous cloud threshold adaptation via `/api/models/online-calibration`.

Quick start:

```bash
python demo_hardware_simulator.py \
    --patient-code INDEMO1 \
    --name "Demo Patient" \
    --email demo.patient@example.com \
    --pattern normal:30,tachy:20,irregular:20,brady:20 \
    --loop \
    --enable-online-calibration
```

Useful options:
- `--cloud-drop-rate 0.2` to emulate intermittent connectivity.
- `--edge-model final_models/tiny_esp32/tiny_transformer_esp32_final_int8.tflite` to force specific tiny model.
- `--queue-file demo_device_queue/pending_payloads.jsonl` to inspect offline backlog.

## Building Standalone .exe Files

To create standalone Windows executables:

### Admin App .exe

```bash
cd frontend/admin_app
pip install pyinstaller
pyinstaller --onefile --windowed admin_dashboard.py -n "ECG Admin"
```

### Patient App .exe

```bash
cd frontend/patient_app
pip install pyinstaller
pyinstaller --onefile --windowed patient_app.py -n "ECG Patient"
```

The .exe files will be in the `dist/` directories.

### Demo Simulator .exe

From project root:

```bash
pyinstaller --onefile --windowed demo_simulator_app.py -n "ECG Demo Simulator"
```

Output:
- `dist/ECG Demo Simulator.exe`

## Workflow

### For Patients

1. **Upload Reading**: Use patient app to upload ECG data from hardware device
2. **Get Prediction**: Backend processes data and returns anomaly prediction
3. **View Result**: Patient sees results immediately with heart rate and anomaly status
4. **Receive Alert**: If anomaly detected, get email + app notification
5. **Request Report**: Generate health reports for sharing with doctors

### For Admins

1. **Monitor Patients**: View all patient data in dashboard
2. **Review Alerts**: Check incoming anomaly alerts with patient context
3. **Acknowledge Alerts**: Confirm receipt and take action
4. **Generate Reports**: Create consolidated health reports for follow-up
5. **Send Notifications**: System automatically sends email alerts

## System Integration

### Hardware → Cloud → Analysis

```
Hardware Device (ESP32, Arduino, etc.)
    ↓ ECG Data (JSON API)
Patient App / Direct API
    ↓ POST /api/readings
Flask Backend
    ↓ 
TensorFlow Model (Transformer/CNN)
    ↓ Prediction
    ↓ Heart Rate Estimation
Admin/Patient Dashboards ← Alert + Report
    ↓
Email Notifications
```

## Troubleshooting

### API Connection Refused
- Check if backend is running on port 5000
- Verify `API_BASE_URL` in app settings
- Check firewall settings

### Email Not Sending
- Verify Gmail credentials in config
- Check if 2FA and App Password are set up
- Check internet connection
- Run `GET /api/email/status?verify=true` and inspect `issues` / `verification_message`
- Ensure `MAIL_DEFAULT_SENDER` is not a placeholder (e.g., `noreply@ecgmonitor.com`)

### Model Not Loading
- Ensure final_models directory path is correct in config.py
- Verify model files (.h5) exist in the directory
- Check file permissions

### Database Errors
- Delete `ecg_monitor.db` to reset database
- Check sqlite3 installation: `pip install pysqlite3`

## Future Enhancements

1. **Real-time Monitoring**: WebSocket support for live streaming
2. **Mobile App**: Companion mobile app for iOS/Android
3. **Advanced Analytics**: More detailed patient analytics and trends
4. **ML Model Retraining**: Auto-retrain models on new data
5. **Cloud Deployment**: Docker containerization for cloud hosting
6. **Medical Integration**: HL7/FHIR standards support
7. **Wearable Integration**: Direct device synchronization

## Support & Contact

For issues or feature requests, please document:
- Steps to reproduce
- Error messages
- System configuration (OS, Python version, etc.)
- Model being used

---

**Version**: 1.0  
**Last Updated**: March 28, 2026  
**Status**: Active Development
