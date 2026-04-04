# Installation Guide

## Prerequisites
- **Python:** 3.8 or higher
- **OS:** Windows, macOS, or Linux
- **Disk:** ~2-3GB (for models and data)
- **RAM:** 4GB minimum (8GB recommended)
- **Internet:** For first-time setup (to download models)

## Step 1: Clone Repository

```bash
git clone <your-repo-url>
cd heart-anomaly-detection
```

## Step 2: Create Virtual Environment

### Windows
```bash
python -m venv venv
.\venv\Scripts\activate
```

### macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

## Step 3: Install Dependencies

### Backend Only (Recommended for first run)
```bash
cd frontend/backend
pip install -r requirements.txt
cd ../..
```

### Full Installation (All components)
```bash
# Backend
pip install -r frontend/backend/requirements.txt

# Patient App
pip install -r frontend/patient_app/requirements.txt

# Admin App
pip install -r frontend/admin_app/requirements.txt
```

## Step 4: Configure Environment

### Option A: Environment Variables (Linux/macOS)
```bash
cp .env.example .env
nano .env  # Edit with your settings
export $(cat .env | xargs)  # Load into shell
```

### Option B: Environment Variables (Windows)
```bash
copy .env.example .env
# Edit .env in Notepad with your SMTP settings
```

### Option C: JSON Config File
```bash
# For SMTP configuration
# Create frontend/backend/config.json with Gmail credentials
# (Already added to .gitignore for security)
```

## Step 5: Verify Installation

### Test Backend
```bash
cd frontend/backend
python app.py
# Should output:
# INFO:model_service:Loaded model: main/ecg_transformer_model_final.h5
# Running on http://127.0.0.1:5000
```

### Test Patient App
```bash
# In new terminal (keep backend running)
cd frontend/patient_app
python patient_app.py
# Should open PyQt5 window
```

### Test Demo Simulator
```bash
# In new terminal
python demo_simulator_app.py
# Should open Tkinter window
```

## Email Configuration (Optional but Recommended)

### Gmail Setup (Required for email alerts)

1. **Enable Gmail App Password:**
   - Go to https://myaccount.google.com/apppasswords (must have 2FA enabled)
   - Select "Mail" and "Windows Computer"
   - Google generates a 16-character app password

2. **Configure .env:**
   ```bash
   MAIL_SERVER=smtp.gmail.com
   MAIL_PORT=587
   MAIL_USE_TLS=true
   MAIL_USERNAME=your.email@gmail.com
   MAIL_PASSWORD=your_16_char_app_password
   MAIL_DEFAULT_SENDER=your.email@gmail.com
   MAIL_DEFAULT_TO=recipient@example.com
   ```

3. **Test Connection:**
   ```bash
   cd frontend/backend
   python -c "from email_service import EmailService; from config import get_config; s=EmailService(get_config()); print(s.verify_connection())"
   # Should show: {'verified': True, ...}
   ```

### Other SMTP Providers

- **Outlook:** smtp-mail.outlook.com:587
- **Yahoo:** smtp.mail.yahoo.com:587 (requires app password)
- **Custom Server:** Adjust host/port in .env

## Troubleshooting Installation

### Issue: `ModuleNotFoundError: No module named 'tensorflow'`
```bash
# Reinstall all requirements
pip install --upgrade -r frontend/backend/requirements.txt
```

### Issue: `Port 5000 already in use`
```bash
# Windows: Find and kill process
netstat -ano | findstr 5000
taskkill /PID <PID> /F

# Linux/macOS: 
lsof -i :5000
kill <PID>

# Or use different port:
# Edit frontend/backend/app.py:
# app.run(host='127.0.0.1', port=5001)  # Change port
```

### Issue: `PermissionError` on Linux/macOS
```bash
chmod +x venv/bin/python
chmod +x frontend/backend/app.py
# Try again
```

### Issue: `No module named 'PyQt5'` when running patient app
```bash
pip install -r frontend/patient_app/requirements.txt
```

## Verify Models Exist

```bash
# Check main model
ls -la final_models/main/
# Should show: ecg_transformer_model_final.h5

# Check tiny models
ls -la final_models/tiny_esp32/
ls -la final_models/tiny_compact/
```

## Next Steps

- Read [README.md](README.md) for system overview
- Read [HOW_TO_RUN.md](HOW_TO_RUN.md) for running instructions
- Read [frontend/QUICKSTART.md](frontend/QUICKSTART.md) for dev setup
- Check API endpoints in [frontend/README.md](frontend/README.md)

## Performance Tips

- **First run:** Models load from disk (~5-10 seconds)
- **Subsequent runs:** Models cached in memory
- **Patient app polling:** Lightweight count endpoint used (minimal bandwidth)
- **Database:** SQLite, single file, no server needed

## Security Checklist

Before deploying:
- [ ] Never commit `.env` or `config.json` files
- [ ] Use App Password for Gmail (not regular password)
- [ ] Rotate SECRET_KEY in production
- [ ] Use strong database backup strategy
- [ ] Review logs for sensitive data before sharing

---

**Installation complete!** Run `python frontend/backend/app.py` to start.
