# 🫀 Heart Anomaly Detection System

A production-ready ECG/PPG analysis system for real-time cardiac anomaly detection using transformer-based deep learning models, with edge deployment support.

**Status:** ✅ Fully operational | **Latest:** IST timezone, SMTP email alerts, GitHub-safe  
**Python:** 3.8+ | **License:** MIT

---

## 🎯 Quick Start

### Prerequisites
- Python 3.8+
- pip / venv
- ~2GB disk space (for models)

### Installation

1. **Clone & setup:**
   ```bash
   git clone <your-repo-url>
   cd heart-anomaly-detection
   python -m venv venv
   source venv/Scripts/activate  # Windows: .\venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   # Backend
   pip install -r frontend/backend/requirements.txt
   
   # Client apps (optional)
   pip install -r frontend/patient_app/requirements.txt
   pip install -r frontend/admin_app/requirements.txt
   ```

3. **Configure environment:**
   ```bash
   cp .env.example .env
   # Edit .env with your settings (especially MAIL_* for alerts)
   ```

4. **Run the system:**
   ```bash
   # Terminal 1: Backend API
   cd frontend/backend
   python app.py
   
   # Terminal 2: Demo simulator (optional)
   python demo_simulator_app.py
   
   # Terminal 3: Patient app (optional)
   cd frontend/patient_app
   python patient_app.py
   ```

**Expected:** Backend runs on http://127.0.0.1:5000 with demo/patient UIs connecting automatically.

---

## 📋 System Components

### Backend API (Flask)
- **Location:** `frontend/backend/`
- **Port:** 5000 (default)
- **Models:** Main transformer (96% accuracy) + Tiny edge models
- **Database:** SQLite with Patient/Reading/Alert/Report tables
- **Email:** SMTP-based alerts (Gmail-ready)

### Client Applications

| App | Framework | Purpose | Location |
|-----|-----------|---------|----------|
| **Patient** | PyQt5 | Real-time readings view, report download | `frontend/patient_app/` |
| **Admin** | PyQt5 | Patient management, alert history | `frontend/admin_app/` |
| **Demo** | Tkinter | Hardware simulator for testing | Root directory |

### ML Models
- **Main:** `final_models/main/` → 96% accuracy, 0.5 threshold
- **Tiny ESP32:** `final_models/tiny_esp32/` → Edge deployment
- **Tiny Compact:** `final_models/tiny_compact/` → Mobile deployment

---

## 🔧 Configuration

### Backend Settings
Edit `.env` or create `frontend/backend/config.json`:

```bash
# Flask
FLASK_ENV=development
SECRET_KEY=your-secret-key

# Email Alerts
MAIL_SERVER=smtp.gmail.com
MAIL_PORT=587
MAIL_USE_TLS=true
MAIL_USERNAME=your.email@gmail.com
MAIL_PASSWORD=your_app_password  # Gmail App Password, not regular password
MAIL_DEFAULT_SENDER=your.email@gmail.com
MAIL_DEFAULT_TO=recipient@example.com
```

**Gmail Setup:**
1. Enable 2FA on your account
2. Generate App Password: https://myaccount.google.com/apppasswords
3. Use 16-char app password in MAIL_PASSWORD

### Patient App Settings
- Backend URL: `http://127.0.0.1:5000` (configurable in app)
- Patient code: e.g., "IN001", "IN002" (created via backend)
- Timezone: IST (+05:30), all times shown in local format

---

## 📊 API Reference

### Core Endpoints

```bash
# Health check
GET /api/health

# Patient Management
POST /api/patients          # Create patient
GET /api/patients           # List all patients
GET /api/patients/<id>      # Get patient details

# Readings
POST /api/patients/<id>/readings     # Submit ECG reading
GET /api/patients/<id>/readings      # Get readings (paginated)
GET /api/patients/<id>/readings/count  # Lightweight - only count

# Alerts
GET /api/alerts             # List recent alerts
POST /api/alerts/<id>/acknowledge  # Mark as read

# Reports
GET /api/patients/<id>/reports      # List reports
POST /api/patients/<id>/reports     # Generate report
GET /api/reports/<id>/download      # Download PDF

# Email
GET /api/email/status?verify=true   # Check SMTP config
POST /api/email/test                # Send test email
```

---

## 🐛 Troubleshooting

### Backend won't start
```bash
# Check Python environment
python --version  # Should be 3.8+

# Verify dependencies
pip install -r frontend/backend/requirements.txt

# Check port 5000 in use
netstat -an | findstr 5000  # Windows
lsof -i :5000              # macOS/Linux
```

### Email alerts not sending
```bash
# Verify SMTP config
curl http://127.0.0.1:5000/api/email/status?verify=true

# Check logs
# Look for "SMTP connection" success/failure messages in backend output

# Common fixes:
# - Wrong app password (use Gmail App Password, not regular password)
# - Missing MAIL_USERNAME or MAIL_PASSWORD
# - Gmail 2FA not enabled
# - Firewall blocking port 587
```

### Patient app shows "No readings"
```bash
# Verify backend is running
curl http://127.0.0.1:5000/api/health

# Check patient exists
curl http://127.0.0.1:5000/api/patients

# Demo simulator: Start it to inject test data
python demo_simulator_app.py
```

---

## 📈 Performance Notes

- **Main model:** ~200ms inference on CPU, 96% accuracy
- **Tiny model:** ~50ms inference, suitable for edge devices (ESP32)
- **API polling:** Optimized count endpoint for UI refresh (minimal payload)
- **Database:** SQLite, single-file, no setup required

---

## 🔐 Security & Privacy

- **Database:** SQLite, local file - treat as sensitive
- **Credentials:** Use `.env` or `config.json` (both in `.gitignore`)
- **Models:** Trained on BIDMC/MIT-BIH public datasets
- **HIPAA:** Not implemented; use only for research/demo

---

## 📚 Documentation

- [**HOW_TO_RUN.md**](HOW_TO_RUN.md) — Step-by-step command reference
- [**MATHEMATICAL_MODEL.md**](MATHEMATICAL_MODEL.md) — Model architecture & training details
- [**frontend/README.md**](frontend/README.md) — Full API & UI documentation
- [**frontend/QUICKSTART.md**](frontend/QUICKSTART.md) — Setup guide for developers

---

## 🧪 Testing

### Full End-to-End Workflow
1. Start backend, demo, patient app
2. Click "Send Reading" in demo → reading appears in patient app
3. If anomaly detected → shows in patient app + admin app
4. Alert triggered → email sent (check configured inbox)
5. Click "Generate Report" → PDF downloaded

### Verify Each Component
```bash
# Backend health
curl http://127.0.0.1:5000/api/health

# Patient list
curl http://127.0.0.1:5000/api/patients

# Reading count only
curl http://127.0.0.1:5000/api/patients/1/readings/count

# Email SMTP
curl http://127.0.0.1:5000/api/email/status?verify=true
```

---

## 🚀 Deployment

### Desktop (Development)
```bash
python app.py              # Direct Python
python -m PyInstaller app.spec  # Build Windows .EXE
```

### Docker (Optional)
```dockerfile
FROM python:3.8
WORKDIR /app
COPY . .
RUN pip install -r frontend/backend/requirements.txt
EXPOSE 5000
CMD ["python", "frontend/backend/app.py"]
```

### Edge (ESP32/Raspberry Pi)
- Use tiny model from `final_models/tiny_esp32/`
- TensorFlow Lite conversion available upon request

---

## 📜 License

MIT License - see [LICENSE](LICENSE) file

---

## 👨‍💻 Contributing

Pull requests welcome! Please:
1. Keep credentials out of commits (use `.env.example`)
2. Test all 3 components (backend, demo, patient app)
3. Update docs for new features
4. Follow existing code style

---

## 📞 Support

- **Issues:** Use GitHub Issues
- **Questions:** Check the docs first (QUICKSTART.md, troubleshooting above)
- **Model retraining:** See `train_*_final.py` scripts in root directory

---

**Built with ❤️ for cardiac health monitoring** | Last updated: April 2026
