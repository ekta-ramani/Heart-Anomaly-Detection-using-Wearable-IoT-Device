# Contributing to Heart Anomaly Detection

We welcome contributions! Please follow these guidelines.

## Development Setup

```bash
# Clone and setup venv
git clone <repo>
cd heart-anomaly-detection
python -m venv venv
source venv/Scripts/activate  # Windows: .\venv\Scripts\activate

# Install dev dependencies
pip install -r frontend/backend/requirements.txt
pip install -r frontend/patient_app/requirements.txt
pip install -r frontend/admin_app/requirements.txt

# Optional: linting/testing
pip install pytest flake8 black
```

## Code Style

- **Python:** PEP 8 compliant
- **Formatting:** Use `black` for consistency
- **Linting:** Run `flake8 .` before committing

```bash
black --line-length 100 frontend/
flake8 --max-line-length=100 frontend/
```

## Before Committing

### 1. Never commit secrets:
```bash
# Good: Use .env or .env.example
MAIL_PASSWORD=your_app_password

# Bad: Hardcoded credentials
MAIL_PASSWORD="actual_password_here"
```

Check `.gitignore` includes:
- `*.env` (except `.env.example`)
- `config.json` (local credentials)
- `ecg_monitor.db` (database)
- `venv/` and build artifacts

### 2. Test all components:
```bash
# Terminal 1: Backend
cd frontend/backend && python app.py

# Terminal 2: Demo simulator
python demo_simulator_app.py

# Terminal 3: Patient app
cd frontend/patient_app && python patient_app.py

# Terminal 4: Admin app (optional)
cd frontend/admin_app && python admin_dashboard.py
```

### 3. Verify no breaking changes:
```bash
# Run full workflow:
# 1. Send reading from demo
# 2. Check patient app displays it
# 3. Verify alert email (if anomaly)
# 4. Generate and download report
# 5. Check admin app acknowledges alert
```

## Pull Request Process

1. **Fork** the repository
2. **Create branch:** `git checkout -b feature/my-feature`
3. **Make changes** with clear commit messages
4. **Test locally** (all 3+ components)
5. **Push:** `git push origin feature/my-feature`
6. **Create PR** with description of changes

### PR Requirements
- ✅ Tests pass locally
- ✅ No hardcoded credentials
- ✅ Documentation updated (README, docstrings)
- ✅ Code follows PEP 8 style
- ✅ All 3 components tested
- ✅ Clear commit messages

## Areas We Need Help

- **ML Model:** Retrain/fine-tune with new datasets (see `train_*_final.py`)
- **UI:** Improve PyQt5 interfaces (patient app, admin dashboard)
- **API:** Add new endpoints or optimize existing ones
- **Edge Deployment:** TensorFlow Lite optimization for ESP32
- **Documentation:** Improve guides and examples
- **Docker:** Add containerization support
- **Tests:** Add unit/integration test coverage

## File Structure Overview

```
frontend/backend/          # Flask API
  ├── app.py              # Main Flask app & routes
  ├── database.py         # SQLAlchemy models
  ├── email_service.py    # SMTP alerts
  ├── model_service.py    # TensorFlow inference
  └── config.py           # Settings & env loader

frontend/patient_app/      # PyQt5 patient UI
  └── patient_app.py

frontend/admin_app/        # PyQt5 admin UI
  └── admin_dashboard.py

demo_simulator_app.py      # Tkinter demo simulator

train_*_final.py           # Model training scripts

final_models/              # Pre-trained models
  ├── main/
  ├── tiny_esp32/
  └── tiny_compact/
```

## Common Tasks

### Adding a new API endpoint:
```python
# In frontend/backend/app.py
@app.route('/api/new-endpoint', methods=['GET', 'POST'])
def new_endpoint():
    # Validate request
    # Process data
    # Return JSON response
    return jsonify({'status': 'success', 'data': ...})
```

### Adding a new database model:
```python
# In frontend/backend/database.py
class NewModel(db.Model):
    __tablename__ = 'new_models'
    id = db.Column(db.Integer, primary_key=True)
    # Add fields here
    
    def to_dict(self):
        return {
            'id': self.id,
            # Serialize fields
        }
```

### Updating UI:
- Patient app: Edit `frontend/patient_app/patient_app.py`
- Admin app: Edit `frontend/admin_app/admin_dashboard.py`
- Demo: Edit `demo_simulator_app.py`

### Retraining models:
```bash
cd frontend/backend
python ../../train_main_transformer_final.py
# New model saved to final_models/main/
```

## Issues & Discussions

- **Bugs:** Open GitHub Issue with reproduction steps
- **Feature Requests:** Describe use case and expected behavior
- **Questions:** Use Discussions (not Issues)

## Code Review Checklist

When reviewing PRs, verify:
- [ ] No credentials hardcoded
- [ ] Code follows PEP 8
- [ ] All tests pass
- [ ] Documentation updated
- [ ] No breaking changes to API
- [ ] Database migrations handled (if applicable)

## Questions?

- Check [README.md](README.md)
- Read [frontend/README.md](frontend/README.md)
- Review existing code for patterns
- Open an Issue for guidance

---

Thank you for contributing! 🙏
