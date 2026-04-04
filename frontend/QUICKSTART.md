# ECG MONITORING FRONTEND - QUICK START GUIDE

## SYSTEM OVERVIEW

This is a complete desktop application system for ECG monitoring with:
- **Flask REST API** - Core backend processing  
- **PyQt5 Admin Dashboard** - For doctors/hospital admin
- **PyQt5 Patient App** - For individual patients

## QUICK START (5 MINUTES)

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Your heart anomaly detection models already trained

### Step 1: Install Dependencies

```bash
# Run setup script (recommended)
python frontend/setup.py

# OR manually install each component:
pip install -r frontend/backend/requirements.txt
pip install -r frontend/admin_app/requirements.txt
pip install -r frontend/patient_app/requirements.txt
```

### Step 2: Configure Backend (Optional but Recommended)

Edit `frontend/backend/config.py`:
- Set `MODELS_DIR` to point to your `final_models/` folder (should be auto-detected)
- Configure email (Gmail):
  - Set `MAIL_USERNAME` and `MAIL_PASSWORD`
  - Or skip this - email will be disabled

### Step 3: Start Components (in this order)

**Terminal 1 - Backend API:**
```bash
cd frontend/backend
python app.py
```
Should see: "Running on http://0.0.0.0:5000"

**Terminal 2 - Admin Dashboard:**
```bash
cd frontend/admin_app
python admin_dashboard.py
```

**Terminal 3 - Patient App:**
```bash
cd frontend/patient_app
python patient_app.py
```

### Step 4: Test with Sample Data

In a 4th terminal:
```bash
python frontend/ini t_test_data.py
```

This creates 3 test patients with sample readings.

## WHAT EACH APP DOES

### Admin Dashboard
- **View all patients** in a database
- **Monitor real-time alerts** for anomalies
- **Generate health reports** (daily/weekly/monthly)
- **Manage care teams** and settings
- **Send notifications** to patients

### Patient App
- **Upload ECG readings** from devices
- **Get instant predictions** (anomaly detected? Yes/No)
- **View health history** graphs and statistics
- **Receive alerts** when something is abnormal
- **Download reports** to share with doctors

### Backend API
- Processes ECG data through your trained models
- Stores all data in SQLite database
- Sends email alerts for critical findings
- Provides REST endpoints for both apps

## FILE STRUCTURE

```
frontend/
├── backend/
│   ├── app.py                 # Flask API - start here
│   ├── database.py            # SQLAlchemy models
│   ├── model_service.py       # TensorFlow model loading
│   ├── email_service.py       # Email notifications
│   ├── config.py              # Settings and config
│   └── requirements.txt        # Python dependencies
│
├── admin_app/
│   ├── admin_dashboard.py     # PyQt5 admin GUI
│   └── requirements.txt
│
├── patient_app/
│   ├── patient_app.py         # PyQt5 patient GUI
│   └── requirements.txt
│
├── README.md                   # Full documentation
├── setup.py                    # Auto-installer
├── init_test_data.py          # Create sample data
└── start.bat                  # Windows quick start
```

## INTEGRATING YOUR MODELS

Your trained models should already be in `final_models/`:
```
final_models/
├── main/
├── strong_retrained/
├── tiny_compact/
├── tiny_esp32/
├── tiny_strong/
└── *.h5 files with your models
```

The system automatically:
1. Finds all `.h5` files in the models directory
2. Loads the first one (or lets you select via API)
3. Uses it for predictions on new ECG data
4. Applies a threshold (default 0.5, adjustable)

To use a specific model, in Admin Dashboard → Settings → Select Model

## API ENDPOINTS REFERENCE

### Patient Operations
```
POST   /api/patients                      # Add new patient
GET    /api/patients                      # List all patients  
GET    /api/patients/<id>                 # Get patient details
PUT    /api/patients/<id>                 # Update patient
GET    /api/patients/<id>/readings        # Get patient's ECG readings
GET    /api/patients/<id>/alerts          # Get patient's alerts
GET    /api/patients/<id>/reports         # Get patient's reports
```

### ECG Reading Analysis
```
POST   /api/readings                      # Upload ECG → get prediction
GET    /api/readings/<id>                 # Get reading details with ECG data
```

### Alerts & Reports
```
POST   /api/alerts/<id>/acknowledge       # Mark alert as reviewed
POST   /api/patients/<id>/reports         # Generate health report
```

### Model Management
```
GET    /api/models                        # List available models
POST   /api/models/<name>/select          # Switch to different model
```

### Health Check
```
GET    /api/health                        # Check if backend is running
```

## COMMON TASKS

### Add a Patient Manually
Admin Dashboard → Patients tab → Add Patient button

### Upload ECG Reading
Patient App → Readings tab → Upload New Reading
- Select CSV file with ECG data
- Add device ID, location, notes (optional)
- Get instant prediction

### Send Alert to Patient
- If anomaly detected: automatic email + app notification
- Configure email in backend/config.py
- For Gmail: use App Password, not regular password

### Generate Patient Report
- Admin: Admin Dashboard → Reports tab
- Patient: Patient App → Reports tab  
- Select date range and generate
- Reports show: # readings, # anomalies, average HR

### Switch ML Model
Admin Dashboard → Settings tab → Select Model
- Choose from models in final_models/
- Adjust anomaly threshold (%threshold)
- Save settings

## EMAIL SETUP (OPTIONAL)

For email alerts to work:

1. **Gmail Setup:**
   - Enable 2-Factor Authentication
   - Create App Password: https://myaccount.google.com/apppasswords
   - Get 16-character password

2. **Edit config.py:**
   ```python
   MAIL_USERNAME = "your.email@gmail.com"
   MAIL_PASSWORD = "your_16_char_app_password"
   ```

3. **Or set environment variables:**
   ```bash
   export MAIL_USERNAME=your.email@gmail.com
   export MAIL_PASSWORD=your_16_char_app_password
   ```

If not configured, app still works but email won't send.

## TROUBLESHOOTING

### "Connection refused" error
- Backend not running or not on port 5000
- Check Terminal 1 where backend.py is running
- Try: `GET http://localhost:5000/api/health` in browser

### Models not loading  
- Check `final_models/` path in config.py
- Verify `.h5` files exist
- Check file permissions
- Try: `GET http://localhost:5000/api/models` to see what's available

### Database errors
- Old database file causing issues? Delete `backend/ecg_monitor.db`
- Database will auto-recreate on next API call

### Email alerts not sending
- Check MAIL_USERNAME and MAIL_PASSWORD in config.py
- Try without email: alerts still work via app
- Check internet connection

### PyQt5 won't import
```bash
# Reinstall PyQt5
pip uninstall PyQt5
pip install PyQt5==5.15.9
```

## NEXT STEPS

### For Testing
1. Run `init_test_data.py` to create sample patients
2. Upload some test ECG readings
3. Verify alerts are generated

### For Production
1. Set up proper email credentials
2. Configure database path (can use PostgreSQL)
3. Install as Windows Service (optional)
4. Create .exe files with PyInstaller (see README.md)

### Building Standalone .EXE
```bash
pip install pyinstaller

# Admin app
cd frontend/admin_app
pyinstaller --onefile --windowed admin_dashboard.py -n "ECG Admin"

# Patient app  
cd frontend/patient_app
pyinstaller --onefile --windowed patient_app.py -n "ECG Patient"
```

Output .exe files will be in `dist/` folders - these can run on any Windows machine!

## SUPPORT

See `README.md` for:
- Detailed API documentation
- Complete database schema
- Advanced configuration options
- Cloud deployment guide
- Mobile app info (coming soon)

---

**Happy monitoring! Questions? Check the README.md or app logs.**
