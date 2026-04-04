"""Flask API for ECG monitoring system."""
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import json
import logging
import tempfile
import threading
from datetime import datetime, timedelta
from werkzeug.utils import secure_filename
import numpy as np
import matplotlib
from scipy import signal

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from database import db, Patient, ECGReading, PPGReading, Alert, Report, to_ist_iso, to_ist_datetime
from config import get_config
from model_service import ModelService
from email_service import EmailService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
config = get_config()
app.config.from_object(config)

# Create logs directory
os.makedirs(config.LOG_DIR, exist_ok=True)
REPORTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), 'reports'))
os.makedirs(REPORTS_DIR, exist_ok=True)

# Initialize extensions
db.init_app(app)
CORS(app)

# Initialize services
model_service = None
email_service = None
_startup_lock = threading.Lock()
_services_ready = False

MIN_VALID_BPM = 40.0
MAX_VALID_BPM = 180.0

INFERENCE_MODEL_PRESETS = {
    # Keep cloud tiny aligned with edge tiny by using the same INT8 TFLite artifact.
    'tiny_esp32': {
        'model': 'tiny_esp32/tiny_transformer_esp32_final_int8.tflite',
        'threshold': 0.89,
    },
    'main': {
        'model': ModelService.TRAINED_DEFAULT_MODEL,
        'threshold': ModelService.TRAINED_DEFAULT_THRESHOLD,
    },
}


def init_services():
    """Initialize services."""
    global model_service, email_service
    model_service = ModelService(config.MODELS_DIR)
    email_service = EmailService(config)
    
    # Always load main transformer model with optimized threshold
    from model_service import ModelService as MS
    model_name = MS.TRAINED_DEFAULT_MODEL
    threshold = MS.TRAINED_DEFAULT_THRESHOLD
    
    if model_service.set_current_model(model_name, threshold):
        logger.info(f"Main model loaded: {model_name} with threshold {threshold}")
    else:
        logger.warning(f"Failed to load main model: {model_name}")


def ensure_runtime_initialized():
    """Initialize DB schema and runtime services once per process."""
    global _services_ready
    if _services_ready:
        return
    with _startup_lock:
        if _services_ready:
            return
        db.create_all()
        init_services()
        _services_ready = True


def _is_valid_bpm(value):
    """Return True if BPM is within a physiologically plausible resting/activity range."""
    if value is None:
        return False
    try:
        bpm = float(value)
    except (TypeError, ValueError):
        return False
    return MIN_VALID_BPM <= bpm <= MAX_VALID_BPM


def _normalize_bpm(value):
    """Normalize BPM by correcting common harmonic over/under-counting."""
    if value is None:
        return None
    try:
        bpm = float(value)
    except (TypeError, ValueError):
        return None
    if bpm <= 0:
        return None

    while bpm > MAX_VALID_BPM:
        bpm /= 2.0
    while bpm < MIN_VALID_BPM:
        bpm *= 2.0

    if _is_valid_bpm(bpm):
        return float(bpm)
    return None


def _resolve_inference_override(payload):
    """Resolve optional per-request model override.

    Accepted payload keys:
    - inference_model: one of {'tiny_esp32', 'main'}
    - inference_threshold: optional float override for chosen model
    """
    model_key = payload.get('inference_model')
    if model_key is None:
        return None

    model_key = str(model_key).strip().lower()
    preset = INFERENCE_MODEL_PRESETS.get(model_key)
    if preset is None:
        raise ValueError(f"Unsupported inference_model '{model_key}'")

    threshold = payload.get('inference_threshold', preset['threshold'])
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        raise ValueError("inference_threshold must be a number")

    if not (0.0 <= threshold <= 1.0):
        raise ValueError("inference_threshold must be in [0, 1]")

    return {
        'model': preset['model'],
        'threshold': threshold,
        'key': model_key,
    }


def _get_bpm_from_reading(reading):
    """Estimate BPM from raw ECG for a reading; fallback to stored BPM if valid."""
    if reading is not None:
        ppg_bpm = _get_ppg_bpm_for_reading(reading.id)
        if ppg_bpm is not None:
            return ppg_bpm

    if reading and reading.ecg_data:
        try:
            ecg_data = json.loads(reading.ecg_data)
            if isinstance(ecg_data, list) and ecg_data:
                estimated = model_service.estimate_heart_rate(
                    ecg_data,
                    int(reading.sampling_rate or 250)
                )
                normalized_est = _normalize_bpm(estimated)
                if normalized_est is not None:
                    return normalized_est
        except Exception:
            pass

    normalized_hr = _normalize_bpm(getattr(reading, 'heart_rate', None))
    if normalized_hr is not None:
        return normalized_hr

    normalized_bpm = _normalize_bpm(getattr(reading, 'bpm', None))
    if normalized_bpm is not None:
        return normalized_bpm

    return None


def _get_ppg_bpm_for_reading(ecg_reading_id, ppg_record=None):
    """Return latest valid PPG-derived BPM linked to an ECG reading."""
    if ecg_reading_id is None:
        return None
    ppg = ppg_record
    if ppg is None:
        ppg = PPGReading.query.filter_by(ecg_reading_id=ecg_reading_id).order_by(PPGReading.reading_timestamp.desc()).first()
    if not ppg:
        return None
    bpm = _normalize_bpm(ppg.bpm_estimated)
    if bpm is not None:
        return bpm

    # Recompute from stored PPG window for older records where BPM was not persisted.
    try:
        ppg_window = json.loads(ppg.ppg_data) if ppg.ppg_data else None
        if isinstance(ppg_window, list) and ppg_window:
            recomputed = _normalize_bpm(
                model_service.estimate_ppg_heart_rate(
                    ppg_window,
                    int(ppg.sampling_rate or 125),
                )
            )
            if recomputed is not None:
                ppg.bpm_estimated = recomputed
                db.session.commit()
                return recomputed
    except Exception:
        db.session.rollback()

    return None


def _classify_anomaly_type(anomaly_detected, bpm):
    """Classify anomaly into tachycardia/bradycardia/general using BPM thresholds."""
    if not anomaly_detected:
        return 'normal', 'No cardiac anomaly detected.'

    if bpm is not None and bpm > 100:
        return 'tachycardia', f"Tachycardia anomaly detected (heart rate: {bpm:.1f} BPM)"
    if bpm is not None and bpm < 60:
        return 'bradycardia', f"Bradycardia anomaly detected (heart rate: {bpm:.1f} BPM)"

    return 'anomaly', 'Cardiac anomaly detected (rhythm irregularity)'


def _build_reading_response(reading, include_ecg_data=False, include_ppg_meta=False, ppg_record=None):
    """Build a response payload with subtype and BPM source enrichment."""
    payload = reading.to_dict()

    ppg = ppg_record
    if ppg is None:
        ppg = PPGReading.query.filter_by(ecg_reading_id=reading.id).order_by(PPGReading.reading_timestamp.desc()).first()
    # Use robust helper so older readings can be recomputed from stored PPG windows.
    ppg_bpm = _get_ppg_bpm_for_reading(reading.id, ppg_record=ppg)

    ecg_bpm = _normalize_bpm(payload.get('heart_rate'))
    if ecg_bpm is None:
        ecg_bpm = _normalize_bpm(payload.get('bpm'))
    if ecg_bpm is None and reading.ecg_data:
        try:
            ecg_data = json.loads(reading.ecg_data)
            if isinstance(ecg_data, list) and ecg_data:
                ecg_bpm = _normalize_bpm(
                    model_service.estimate_heart_rate(ecg_data, int(reading.sampling_rate or 250))
                )
                if ecg_bpm is None:
                    ecg_bpm = _estimate_bpm_from_waveform(ecg_data, int(reading.sampling_rate or 250))
        except Exception:
            ecg_bpm = None

    fused_bpm = ppg_bpm if ppg_bpm is not None else ecg_bpm
    payload['heart_rate'] = fused_bpm
    payload['bpm'] = fused_bpm
    if ppg_bpm is not None:
        payload['heart_rate_source'] = 'ppg'
    elif ecg_bpm is not None:
        payload['heart_rate_source'] = 'ecg'
    else:
        payload['heart_rate_source'] = 'unknown'
    anomaly_type, _ = _classify_anomaly_type(bool(payload.get('anomaly_detected')), fused_bpm)
    payload['anomaly_type'] = anomaly_type

    if include_ecg_data:
        payload['ecg_data'] = json.loads(reading.ecg_data)

    if include_ppg_meta and ppg:
        payload['ppg'] = {
            'sampling_rate': ppg.sampling_rate,
            'duration_seconds': ppg.duration_seconds,
            'bpm_estimated': ppg.bpm_estimated,
            'source': ppg.source,
        }

    return payload


def _analyze_reading_from_raw(reading):
    """Run model + BPM estimation on a stored raw ECG reading."""
    ppg_bpm = _get_ppg_bpm_for_reading(getattr(reading, 'id', None))

    result = {
        'anomaly': bool(getattr(reading, 'anomaly_detected', False)),
        'confidence': float(getattr(reading, 'anomaly_confidence', 0.0) or 0.0),
        'bpm': ppg_bpm if ppg_bpm is not None else _normalize_bpm(getattr(reading, 'heart_rate', None))
    }

    if not reading or not reading.ecg_data:
        return result

    try:
        ecg_data = json.loads(reading.ecg_data)
        if not isinstance(ecg_data, list) or len(ecg_data) == 0:
            return result

        prediction = model_service.predict(ecg_data)
        sampling_rate = int(reading.sampling_rate or 250)
        bpm = ppg_bpm
        if bpm is None:
            bpm = _normalize_bpm(model_service.estimate_heart_rate(ecg_data, sampling_rate))
        if bpm is None:
            bpm = _estimate_bpm_from_waveform(ecg_data, sampling_rate)

        result['anomaly'] = bool(prediction.get('anomaly', False))
        result['confidence'] = float(prediction.get('confidence', 0.0) or 0.0)
        result['bpm'] = bpm

        # Keep reading record aligned with latest model pass.
        reading.anomaly_detected = result['anomaly']
        reading.anomaly_confidence = result['confidence']
        reading.model_used = prediction.get('model', reading.model_used)
        reading.heart_rate = bpm
        reading.bpm = bpm
    except Exception:
        return result

    return result


def _estimate_bpm_from_waveform(ecg_data, sampling_rate=250):
    """Estimate BPM from raw ECG using spectral + peak fallback."""
    try:
        arr = np.asarray(ecg_data, dtype=np.float32).flatten()
        if arr.size < max(250, int(2 * sampling_rate)):
            return None

        detrended = signal.detrend(arr)
        freqs, power = signal.welch(
            detrended,
            fs=float(sampling_rate),
            nperseg=min(1024, detrended.size)
        )
        band = (freqs >= 0.67) & (freqs <= 3.0)
        if np.any(band):
            dominant_hz = float(freqs[band][int(np.argmax(power[band]))])
            spectral_bpm = _normalize_bpm(dominant_hz * 60.0)
            if spectral_bpm is not None:
                return spectral_bpm

        # Fallback to simple peak-based estimate
        centered = detrended - np.mean(detrended)
        min_distance = max(1, int(sampling_rate * (60.0 / 180.0)))
        peaks, _ = signal.find_peaks(
            np.abs(centered),
            distance=min_distance,
            prominence=max(0.02, float(np.std(centered) * 0.2))
        )
        if peaks.size < 2:
            return None
        rr = np.diff(peaks).astype(np.float32) / float(sampling_rate)
        rr = rr[(rr >= 0.33) & (rr <= 1.5)]
        if rr.size == 0:
            return None
        bpm = 60.0 / float(np.median(rr))
        return _normalize_bpm(bpm)
    except Exception:
        return None


# ============================================================================
# PATIENT MANAGEMENT ROUTES
# ============================================================================

@app.route('/api/patients', methods=['POST'])
def create_patient():
    """Create a new patient."""
    try:
        data = request.get_json()
        
        patient = Patient(
            patient_id=data['patient_id'],
            name=data['name'],
            age=data.get('age'),
            gender=data.get('gender'),
            email=data['email'],
            phone=data.get('phone'),
            medical_history=data.get('medical_history'),
            emergency_contact=data.get('emergency_contact')
        )
        
        db.session.add(patient)
        db.session.commit()
        
        logger.info(f"Patient created: {patient.patient_id}")
        return jsonify(patient.to_dict()), 201
    except Exception as e:
        logger.error(f"Error creating patient: {str(e)}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/patients', methods=['GET'])
def get_patients():
    """Get all patients."""
    try:
        patients = Patient.query.all()
        return jsonify([p.to_dict() for p in patients]), 200
    except Exception as e:
        logger.error(f"Error retrieving patients: {str(e)}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/patients/<int:patient_id>', methods=['GET'])
def get_patient(patient_id):
    """Get patient by ID."""
    try:
        patient = Patient.query.get(patient_id)
        if not patient:
            return jsonify({'error': 'Patient not found'}), 404
        return jsonify(patient.to_dict()), 200
    except Exception as e:
        logger.error(f"Error retrieving patient: {str(e)}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/patients/<int:patient_id>', methods=['PUT'])
def update_patient(patient_id):
    """Update patient information."""
    try:
        patient = Patient.query.get(patient_id)
        if not patient:
            return jsonify({'error': 'Patient not found'}), 404
        
        data = request.get_json()
        patient.name = data.get('name', patient.name)
        patient.age = data.get('age', patient.age)
        patient.gender = data.get('gender', patient.gender)
        patient.email = data.get('email', patient.email)
        patient.phone = data.get('phone', patient.phone)
        patient.medical_history = data.get('medical_history', patient.medical_history)
        patient.emergency_contact = data.get('emergency_contact', patient.emergency_contact)
        patient.updated_at = datetime.utcnow()
        
        db.session.commit()
        logger.info(f"Patient updated: {patient.patient_id}")
        return jsonify(patient.to_dict()), 200
    except Exception as e:
        logger.error(f"Error updating patient: {str(e)}")
        return jsonify({'error': str(e)}), 400


# ============================================================================
# ECG READING ROUTES
# ============================================================================

@app.route('/api/readings', methods=['POST'])
def upload_reading():
    """Upload ECG reading for analysis."""
    try:
        data = request.get_json()
        patient_code = data['patient_id']
        ecg_data = data['ecg_data']
        ppg_data = data.get('ppg_data')
        
        # Validate patient exists and get database ID
        patient = Patient.query.filter_by(patient_id=patient_code).first()
        if not patient:
            return jsonify({'error': 'Patient not found'}), 404
        
        patient_db_id = patient.id
        
        # Get prediction (optionally using per-request model override)
        override = _resolve_inference_override(data)
        if override:
            prediction = model_service.predict_with_model(
                ecg_data,
                model_name=override['model'],
                threshold=override['threshold'],
            )
        else:
            prediction = model_service.predict(ecg_data)
        
        # Estimate heart rate (prefer PPG if provided, else ECG fallback)
        sampling_rate = data.get('sampling_rate', 250)
        ecg_hr = _normalize_bpm(model_service.estimate_heart_rate(ecg_data, sampling_rate))

        ppg_hr = None
        ppg_sampling_rate = int(data.get('ppg_sampling_rate', 125))
        if ppg_data is not None:
            ppg_hr = _normalize_bpm(model_service.estimate_ppg_heart_rate(ppg_data, ppg_sampling_rate))

        heart_rate = ppg_hr if ppg_hr is not None else ecg_hr
        if ppg_hr is not None:
            heart_rate_source = 'ppg'
        elif ecg_hr is not None:
            heart_rate_source = 'ecg'
        else:
            heart_rate_source = 'unknown'

        anomaly_type, anomaly_message = _classify_anomaly_type(prediction['anomaly'], heart_rate)
        
        # Create reading record
        reading = ECGReading(
            patient_id=patient_db_id,
            ecg_data=json.dumps(ecg_data if isinstance(ecg_data, list) else ecg_data.tolist()),
            sampling_rate=sampling_rate,
            duration_seconds=len(ecg_data) / sampling_rate,
            anomaly_detected=prediction['anomaly'],
            anomaly_confidence=prediction['confidence'],
            model_used=prediction['model'] if ppg_hr is None else f"{prediction['model']} + ppg_hr",
            heart_rate=heart_rate,
            bpm=heart_rate,
            device_id=data.get('device_id'),
            location=data.get('location'),
            notes=data.get('notes')
        )
        
        db.session.add(reading)
        db.session.commit()

        if ppg_data is not None:
            ppg_payload = ppg_data if isinstance(ppg_data, list) else np.asarray(ppg_data).flatten().tolist()
            ppg_reading = PPGReading(
                patient_id=patient_db_id,
                ecg_reading_id=reading.id,
                ppg_data=json.dumps(ppg_payload),
                sampling_rate=ppg_sampling_rate,
                duration_seconds=(len(ppg_payload) / float(ppg_sampling_rate)) if ppg_sampling_rate > 0 else None,
                bpm_estimated=ppg_hr,
                source=data.get('ppg_source', 'device')
            )
            db.session.add(ppg_reading)
            db.session.commit()
        
        # Create alert if anomaly detected
        if prediction['anomaly']:
            severity = _determine_severity(prediction['confidence'])
            if anomaly_type in ('tachycardia', 'bradycardia'):
                severity = 'high'

            alert = Alert(
                patient_id=patient_db_id,
                reading_id=reading.id,
                alert_type=anomaly_type,
                severity=severity,
                message=anomaly_message
            )
            db.session.add(alert)
            db.session.commit()
            
            # Send email alert
            email_service.send_anomaly_alert(
                patient.email,
                patient.name,
                {
                    'timestamp': to_ist_iso(reading.reading_timestamp),
                    'heart_rate': heart_rate,
                    'heart_rate_source': heart_rate_source,
                    'anomaly_type': anomaly_type
                }
            )
            
            logger.warning(f"Anomaly detected for patient {patient_code}: {prediction['confidence']:.2%}")
        
        return jsonify({
            'reading_id': reading.id,
            'prediction': prediction,
            'inference_model_key': override['key'] if override else 'main',
            'heart_rate': heart_rate,
            'heart_rate_source': heart_rate_source,
            'anomaly_type': anomaly_type,
            'alert_created': prediction['anomaly']
        }), 201
        
    except Exception as e:
        logger.error(f"Error uploading reading: {str(e)}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/patients/<int:patient_id>/readings', methods=['GET'])
def get_patient_readings(patient_id):
    """Get all readings for a patient."""
    try:
        patient = Patient.query.get(patient_id)
        if not patient:
            return jsonify({'error': 'Patient not found'}), 404
        
        # Optional filtering by date range
        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')
        
        query = ECGReading.query.filter_by(patient_id=patient_id)
        
        if start_date:
            start = datetime.fromisoformat(start_date)
            query = query.filter(ECGReading.reading_timestamp >= start)
        
        if end_date:
            end = datetime.fromisoformat(end_date)
            query = query.filter(ECGReading.reading_timestamp <= end)
        
        readings = query.order_by(ECGReading.reading_timestamp.desc()).all()
        reading_ids = [r.id for r in readings]

        latest_ppg_by_reading_id = {}
        if reading_ids:
            # Reduce N+1 lookups by fetching all candidate PPG rows in one query.
            ppg_rows = PPGReading.query.filter(PPGReading.ecg_reading_id.in_(reading_ids)).order_by(
                PPGReading.ecg_reading_id.asc(),
                PPGReading.reading_timestamp.desc(),
            ).all()
            for row in ppg_rows:
                latest_ppg_by_reading_id.setdefault(row.ecg_reading_id, row)

        return jsonify([
            _build_reading_response(r, ppg_record=latest_ppg_by_reading_id.get(r.id))
            for r in readings
        ]), 200
    except Exception as e:
        logger.error(f"Error retrieving readings: {str(e)}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/patients/<int:patient_id>/readings/count', methods=['GET'])
def get_patient_readings_count(patient_id):
    """Get lightweight reading count for a patient (used by polling UIs)."""
    try:
        patient = Patient.query.get(patient_id)
        if not patient:
            return jsonify({'error': 'Patient not found'}), 404

        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')

        query = ECGReading.query.filter_by(patient_id=patient_id)

        if start_date:
            query = query.filter(ECGReading.reading_timestamp >= datetime.fromisoformat(start_date))
        if end_date:
            query = query.filter(ECGReading.reading_timestamp <= datetime.fromisoformat(end_date))

        return jsonify({'count': query.count()}), 200
    except Exception as e:
        logger.error(f"Error retrieving readings count: {str(e)}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/readings/<int:reading_id>', methods=['GET'])
def get_reading(reading_id):
    """Get specific reading."""
    try:
        reading = ECGReading.query.get(reading_id)
        if not reading:
            return jsonify({'error': 'Reading not found'}), 404
        result = _build_reading_response(reading, include_ecg_data=True, include_ppg_meta=True)

        return jsonify(result), 200
    except Exception as e:
        logger.error(f"Error retrieving reading: {str(e)}")
        return jsonify({'error': str(e)}), 400


# ============================================================================
# ALERT ROUTES
# ============================================================================

@app.route('/api/patients/<int:patient_id>/alerts', methods=['GET'])
def get_patient_alerts(patient_id):
    """Get alerts for a patient."""
    try:
        patient = Patient.query.get(patient_id)
        if not patient:
            return jsonify({'error': 'Patient not found'}), 404
        
        # Optional filter unacknowledged only
        unacknowledged_only = request.args.get('unacknowledged_only', 'false').lower() == 'true'
        
        query = Alert.query.filter_by(patient_id=patient_id)
        if unacknowledged_only:
            query = query.filter_by(acknowledged=False)
        
        alerts = query.order_by(Alert.created_at.desc()).all()
        return jsonify([a.to_dict() for a in alerts]), 200
    except Exception as e:
        logger.error(f"Error retrieving alerts: {str(e)}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/alerts/<int:alert_id>/acknowledge', methods=['POST'])
def acknowledge_alert(alert_id):
    """Acknowledge an alert."""
    try:
        data = request.get_json() or {}
        alert = Alert.query.get(alert_id)
        
        if not alert:
            return jsonify({'error': 'Alert not found'}), 404
        
        alert.acknowledged = True
        alert.acknowledged_at = datetime.utcnow()
        alert.acknowledged_by = data.get('acknowledged_by', 'Unknown')
        
        db.session.commit()
        logger.info(f"Alert acknowledged: {alert_id}")
        return jsonify(alert.to_dict()), 200
    except Exception as e:
        logger.error(f"Error acknowledging alert: {str(e)}")
        return jsonify({'error': str(e)}), 400


# ============================================================================
# REPORT ROUTES
# ============================================================================

@app.route('/api/patients/<int:patient_id>/reports', methods=['POST'])
def generate_report(patient_id):
    """Generate a health report for patient."""
    try:
        patient = Patient.query.get(patient_id)
        if not patient:
            return jsonify({'error': 'Patient not found'}), 404
        
        data = request.get_json() or {}
        report_type = data.get('report_type', 'manual')
        
        # Get readings for period
        days_back = {'daily': 1, 'weekly': 7, 'monthly': 30}.get(report_type, 7)
        period_start = datetime.utcnow() - timedelta(days=days_back)
        period_end = datetime.utcnow()
        
        readings = ECGReading.query.filter(
            ECGReading.patient_id == patient_id,
            ECGReading.reading_timestamp >= period_start,
            ECGReading.reading_timestamp <= period_end
        ).all()
        
        # Re-run model analysis on raw ECG for each reading to build report metrics.
        analyzed = [_analyze_reading_from_raw(r) for r in readings]
        db.session.commit()

        total_readings = len(readings)
        anomalies = sum(1 for item in analyzed if item['anomaly'])
        tachy_count = sum(1 for item in analyzed if item['anomaly'] and item['bpm'] is not None and item['bpm'] > 100)
        brady_count = sum(1 for item in analyzed if item['anomaly'] and item['bpm'] is not None and item['bpm'] < 60)
        general_count = max(0, anomalies - tachy_count - brady_count)
        hr_values = [item['bpm'] for item in analyzed if item['bpm'] is not None]
        avg_hr = float(np.mean(hr_values)) if hr_values else 0.0
        confidence_values = [item['confidence'] for item in analyzed if item['confidence'] is not None]
        max_confidence = float(np.max(confidence_values)) if confidence_values else 0.0
        hrv = float(np.std(hr_values)) if len(hr_values) > 1 else 0.0
        monitored_minutes = float(sum((r.duration_seconds or 0.0) for r in readings) / 60.0)
        usable_hr_readings = len(hr_values)
        rhythm_stability = _classify_rhythm_stability(hrv)

        latest_reading = max(readings, key=lambda r: r.reading_timestamp) if readings else None
        ecg_waveform = _extract_ecg_waveform(latest_reading)

        summary_text = (
            f"Report for {patient.name} from {period_start.date()} to {period_end.date()}. "
            f"Total readings: {total_readings}, Anomalies: {anomalies}, "
            f"Average heart rate: {float(avg_hr):.1f} BPM. "
            f"Rhythm stability: {rhythm_stability}. "
            f"Subtype mix T/B/G: {tachy_count}/{brady_count}/{general_count}."
        )
        recommendation_text = _build_recommendations(anomalies, total_readings, avg_hr, max_confidence)
        
        # Create report
        report = Report(
            patient_id=patient_id,
            report_type=report_type,
            period_start=period_start,
            period_end=period_end,
            total_readings=total_readings,
            anomalies_detected=anomalies,
            average_heart_rate=float(avg_hr),
            heart_rate_variability=hrv,
            summary=summary_text,
            recommendations=recommendation_text
        )
        
        db.session.add(report)
        db.session.commit()

        pdf_path = _generate_professional_pdf(
            report=report,
            patient=patient,
            readings=readings,
            ecg_waveform=ecg_waveform,
            rhythm_stability=rhythm_stability,
            monitored_minutes=monitored_minutes,
            usable_hr_readings=usable_hr_readings
        )
        report.file_path = pdf_path
        db.session.commit()
        
        # Send report email to the patient's saved email unless explicitly disabled
        should_send_email = data.get('send_email', True)
        if should_send_email and patient.email:
            report_payload = report.to_dict()
            report_payload['recommendations'] = report.recommendations
            email_ok = email_service.send_report_email(
                patient.email,
                patient.name,
                report_data=report_payload,
                report_path=report.file_path
            )
            if not email_ok:
                logger.warning(f"Report email send failed for patient {patient_id} ({patient.email})")
        
        logger.info(f"Report generated for patient {patient_id}")
        return jsonify(report.to_dict()), 201
    except Exception as e:
        logger.error(f"Error generating report: {str(e)}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/patients/<int:patient_id>/reports', methods=['GET'])
def get_patient_reports(patient_id):
    """Get all reports for a patient."""
    try:
        patient = Patient.query.get(patient_id)
        if not patient:
            return jsonify({'error': 'Patient not found'}), 404
        
        reports = Report.query.filter_by(patient_id=patient_id).order_by(
            Report.generated_at.desc()
        ).all()
        
        return jsonify([r.to_dict() for r in reports]), 200
    except Exception as e:
        logger.error(f"Error retrieving reports: {str(e)}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/reports/<int:report_id>/download', methods=['GET'])
def download_report(report_id):
    """Download generated PDF report."""
    try:
        report = Report.query.get(report_id)
        if not report:
            return jsonify({'error': 'Report not found'}), 404
        if not report.file_path:
            return jsonify({'error': 'Report file not found'}), 404

        report_path = report.file_path
        if not os.path.isabs(report_path):
            report_path = os.path.abspath(os.path.join(config.PROJECT_ROOT, report_path))

        if not os.path.isfile(report_path):
            return jsonify({'error': 'Report file not found'}), 404

        filename = os.path.basename(report_path)
        return send_file(report_path, as_attachment=True, download_name=filename)
    except Exception as e:
        logger.error(f"Error downloading report {report_id}: {str(e)}")
        return jsonify({'error': str(e)}), 400


# ============================================================================
# MODEL MANAGEMENT ROUTES
# ============================================================================

@app.route('/api/models', methods=['GET'])
def list_models():
    """List available models."""
    try:
        models = model_service.get_available_models()
        return jsonify({
            'models': models,
            'current_model': model_service.current_model_name if model_service.current_model else None,
            'threshold': model_service.threshold
        }), 200
    except Exception as e:
        logger.error(f"Error listing models: {str(e)}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/models/<path:model_name>/select', methods=['POST'])
def select_model(model_name):
    """Select which model to use."""
    try:
        data = request.get_json() or {}
        threshold = data.get('threshold', model_service.TRAINED_DEFAULT_THRESHOLD)

        if model_service.set_current_model(model_name, threshold):
            return jsonify({
                'current_model': model_name,
                'threshold': threshold,
                'status': 'success'
            }), 200
        else:
            return jsonify({'error': 'Failed to load model'}), 400
    except Exception as e:
        logger.error(f"Error selecting model: {str(e)}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/models/online-calibration', methods=['POST'])
def online_calibration():
    """Adjust model threshold using recent confidence distribution as online calibration."""
    try:
        data = request.get_json() or {}
        window_size = int(data.get('window_size', 200))
        target_anomaly_rate = float(data.get('target_anomaly_rate', 0.12))
        min_threshold = float(data.get('min_threshold', 0.20))
        max_threshold = float(data.get('max_threshold', 0.90))

        window_size = max(20, min(5000, window_size))
        target_anomaly_rate = max(0.01, min(0.50, target_anomaly_rate))
        min_threshold = max(0.01, min(0.99, min_threshold))
        max_threshold = max(min_threshold, min(0.99, max_threshold))

        recent_readings = ECGReading.query.order_by(ECGReading.reading_timestamp.desc()).limit(window_size).all()
        confidences = [
            float(r.anomaly_confidence)
            for r in recent_readings
            if getattr(r, 'anomaly_confidence', None) is not None
        ]

        if not confidences:
            return jsonify({
                'status': 'skipped',
                'reason': 'not-enough-confidence-data',
                'samples': 0,
                'threshold': model_service.threshold,
            }), 200

        # Quantile-based adaptive threshold to maintain target anomaly alert rate.
        previous_threshold = float(model_service.threshold)
        quantile = max(0.0, min(1.0, 1.0 - target_anomaly_rate))
        proposed = float(np.quantile(np.asarray(confidences, dtype=np.float32), quantile))
        calibrated = float(max(min_threshold, min(max_threshold, proposed)))
        model_service.threshold = calibrated

        observed_anomaly_rate = float(np.mean(np.asarray(confidences) >= calibrated))
        return jsonify({
            'status': 'updated',
            'samples': len(confidences),
            'target_anomaly_rate': target_anomaly_rate,
            'observed_anomaly_rate': observed_anomaly_rate,
            'threshold_old': previous_threshold,
            'threshold_new': calibrated,
            'window_size': window_size,
        }), 200
    except Exception as e:
        logger.error(f"Error in online calibration: {str(e)}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/email/status', methods=['GET'])
def email_status():
    """Return SMTP configuration status, optionally with live verification."""
    try:
        verify = request.args.get('verify', 'false').strip().lower() in ('1', 'true', 'yes', 'on')
        status = email_service.verify_connection() if verify else email_service.validate_settings()
        return jsonify(status), 200
    except Exception as e:
        logger.error(f"Error checking email status: {str(e)}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/email/test', methods=['POST'])
def email_test_send():
    """Send a diagnostic test email to validate delivery."""
    try:
        data = request.get_json() or {}
        recipient = data.get('recipient')
        status = email_service.verify_connection()
        if not status.get('verified'):
            return jsonify({
                'sent': False,
                'status': status,
                'error': status.get('verification_message') or 'SMTP verification failed'
            }), 400

        subject = data.get('subject') or 'ECG Monitor SMTP Test'
        body = data.get('body') or (
            'This is a test email from ECG Monitoring backend.\n\n'
            f'Timestamp (IST): {to_ist_iso(datetime.utcnow())}\n'
            'If you received this, SMTP is configured correctly.'
        )
        sent = email_service.send_email(recipient, subject, body)
        code = 200 if sent else 400
        return jsonify({
            'sent': bool(sent),
            'recipient': recipient or email_service.default_to,
            'status': email_service.validate_settings(),
            'error': None if sent else email_service.last_error,
        }), code
    except Exception as e:
        logger.error(f"Error sending test email: {str(e)}")
        return jsonify({'error': str(e)}), 400


# ============================================================================
# HEALTH CHECK
# ============================================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """API health check."""
    email_status_data = email_service.validate_settings() if email_service else {}
    return jsonify({
        'status': 'healthy',
        'timestamp': to_ist_iso(datetime.utcnow()),
        'model_loaded': model_service.current_model is not None,
        'current_model': model_service.current_model_name if model_service.current_model else None,
        'email_ready': bool(email_status_data.get('ready')),
        'email_sender': email_status_data.get('sender')
    }), 200


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def _determine_severity(confidence):
    """Determine alert severity based on confidence."""
    if confidence >= 0.9:
        return 'critical'
    elif confidence >= 0.8:
        return 'high'
    elif confidence >= 0.7:
        return 'medium'
    else:
        return 'low'


def _extract_ecg_waveform(reading):
    """Extract ECG waveform list from stored reading JSON."""
    if not reading or not reading.ecg_data:
        return []
    try:
        waveform = json.loads(reading.ecg_data)
        arr = np.asarray(waveform).astype(float).flatten()
        if arr.size == 0:
            return []
        max_points = 3000
        if arr.size > max_points:
            step = int(np.ceil(arr.size / max_points))
            arr = arr[::step]
        return arr.tolist()
    except Exception:
        return []


def _build_recommendations(anomalies, total_readings, avg_hr, max_confidence):
    """Create concise, report-style recommendations."""
    if total_readings == 0:
        return "No ECG readings were available in the selected period. Continue routine monitoring."
    if anomalies > 0 and max_confidence >= 0.8:
        return (
            "Significant anomalies were detected. A cardiology consultation is recommended. "
            "If symptoms like chest pain, dizziness, or breathlessness occur, seek immediate care."
        )
    if anomalies > 0:
        return "Intermittent anomalies were detected. Repeat monitoring and clinical follow-up are advised."
    if avg_hr and (avg_hr > 105 or avg_hr < 55):
        return "Heart rate trend is outside typical resting range. Consider medical review if persistent."
    return "No significant anomaly burden detected in this period. Continue routine ECG monitoring."


def _classify_rhythm_stability(hrv):
    """Classify HR variability into an easy-to-read rhythm stability label."""
    if hrv is None:
        return 'Unknown'
    if hrv < 8:
        return 'Stable'
    if hrv < 16:
        return 'Mildly Variable'
    return 'Variable'


def _generate_waveform_image(ecg_waveform):
    """Render ECG waveform plot and return temporary PNG path."""
    if not ecg_waveform:
        return None

    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=180)
    ax.set_facecolor('#fff8f8')
    ax.plot(ecg_waveform, color='#b00020', linewidth=1.25)
    ax.set_title('Lead-I Trend (Latest Reading)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Sample Index', fontsize=9)
    ax.set_ylabel('Amplitude (a.u.)', fontsize=9)

    # ECG paper style grid
    ax.minorticks_on()
    ax.grid(which='major', color='#f2a7a7', linestyle='-', linewidth=0.45, alpha=0.7)
    ax.grid(which='minor', color='#f7cfcf', linestyle='-', linewidth=0.25, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_color('#8a8a8a')
        spine.set_linewidth(0.7)

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
    tmp_path = tmp.name
    tmp.close()
    fig.tight_layout()
    fig.savefig(tmp_path)
    plt.close(fig)
    return tmp_path


def _draw_wrapped_text(pdf, text, x, y, max_width, line_height=12):
    """Draw wrapped text on PDF and return updated y-position."""
    lines = _wrap_text_lines(pdf, str(text), max_width)
    if not lines:
        return y
    for line in lines:
        pdf.drawString(x, y, line)
        y -= line_height
    return y


def _wrap_text_lines(pdf, text, max_width, font_name=None, font_size=None):
    """Split text into lines that fit max_width for current PDF font metrics."""
    if font_name is None:
        font_name = getattr(pdf, '_fontname', 'Helvetica')
    if font_size is None:
        font_size = getattr(pdf, '_fontsize', 10)

    words = str(text).split()
    if not words:
        return []

    lines = []
    line = words[0]
    for word in words[1:]:
        candidate = f"{line} {word}"
        if pdf.stringWidth(candidate, font_name, font_size) <= max_width:
            line = candidate
        else:
            lines.append(line)
            line = word
    lines.append(line)
    return lines


def _draw_header(pdf, width, height, margin, report, patient):
    """Draw professional report header and return starting y."""
    top = height - margin
    band_h = 20 * mm
    pdf.setFillColor(colors.HexColor('#8b0f1a'))
    pdf.roundRect(margin, top - band_h, width - 2 * margin, band_h, 4, stroke=0, fill=1)

    pdf.setFillColor(colors.white)
    pdf.setFont('Helvetica-Bold', 14)
    pdf.drawString(margin + 8, top - 16, 'ECG CARDIAC MONITORING REPORT')
    pdf.setFont('Helvetica', 8.8)
    pdf.drawString(margin + 8, top - 27, f"Patient: {patient.name} ({patient.patient_id})")
    pdf.drawRightString(width - margin - 8, top - 16, f"Report #{report.id}")
    generated_ist = to_ist_datetime(report.generated_at)
    generated_text = generated_ist.strftime('%Y-%m-%d %H:%M IST') if generated_ist else 'N/A'
    pdf.drawRightString(width - margin - 8, top - 27, generated_text)

    return top - band_h - 10


def _draw_footer(pdf, width, margin):
    """Draw footer elements for the page."""
    footer_y = 12 * mm
    pdf.setStrokeColor(colors.HexColor('#c9c9c9'))
    pdf.line(margin, footer_y + 5, width - margin, footer_y + 5)
    pdf.setFont('Helvetica-Oblique', 8)
    pdf.setFillColor(colors.HexColor('#666666'))
    pdf.drawString(margin, footer_y, 'Automated ECG analytics report. Use with clinical judgment.')
    pdf.drawRightString(width - margin, footer_y, 'ECG Monitoring System')


def _draw_section_title(pdf, title, x, y, width):
    """Draw section title in a subtle band and return next y."""
    h = 7 * mm
    pdf.setFillColor(colors.HexColor('#f6e8ea'))
    pdf.roundRect(x, y - h + 2, width, h, 2, stroke=0, fill=1)
    pdf.setFillColor(colors.HexColor('#7f0d18'))
    pdf.setFont('Helvetica-Bold', 11)
    pdf.drawString(x + 6, y - 11, title)
    return y - h - 2


def _generate_professional_pdf(report, patient, readings, ecg_waveform, rhythm_stability, monitored_minutes, usable_hr_readings):
    """Generate professional-style PDF report including ECG waveform."""
    ts_ist = to_ist_datetime(datetime.utcnow())
    timestamp = ts_ist.strftime('%Y%m%d_%H%M%S') if ts_ist else datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    file_name = f"ecg_report_{patient.patient_id}_{report.id}_{timestamp}.pdf"
    file_path = os.path.join(REPORTS_DIR, secure_filename(file_name))

    pdf = canvas.Canvas(file_path, pagesize=A4)
    width, height = A4
    margin = 14 * mm
    content_w = width - 2 * margin
    y = _draw_header(pdf, width, height, margin, report, patient)

    # Patient details card
    y = _draw_section_title(pdf, 'Patient Information', margin, y, content_w)
    card_h = 24 * mm
    pdf.setStrokeColor(colors.HexColor('#d5d5d5'))
    pdf.setFillColor(colors.white)
    pdf.roundRect(margin, y - card_h, content_w, card_h, 3, stroke=1, fill=1)
    left_x = margin + 8
    right_x = margin + content_w / 2 + 4
    row_y = y - 12

    pdf.setFillColor(colors.HexColor('#1f1f1f'))
    pdf.setFont('Helvetica', 8.8)
    left_lines = [
        f"Name: {patient.name}",
        f"Patient ID: {patient.patient_id}",
        f"Age/Gender: {patient.age if patient.age is not None else 'N/A'} / {patient.gender or 'N/A'}",
        f"Phone: {patient.phone or 'N/A'}"
    ]
    right_lines = [
        f"Email: {patient.email}",
        f"Emergency: {patient.emergency_contact or 'N/A'}",
        f"Report Type: {report.report_type.title()}",
        f"Period: {report.period_start.strftime('%d %b %Y')} - {report.period_end.strftime('%d %b %Y')}"
    ]
    for i in range(4):
        pdf.drawString(left_x, row_y - i * 12, left_lines[i])
        pdf.drawString(right_x, row_y - i * 12, right_lines[i])
    y -= (card_h + 8)

    # Metrics table
    y = _draw_section_title(pdf, 'Key Clinical Metrics', margin, y, content_w)
    table_h = 28 * mm
    pdf.setStrokeColor(colors.HexColor('#d5d5d5'))
    pdf.roundRect(margin, y - table_h, content_w, table_h, 3, stroke=1, fill=0)

    metrics = [
        ('Total Readings', str(report.total_readings)),
        ('Anomalies Detected', str(report.anomalies_detected)),
        ('Avg Heart Rate', f"{report.average_heart_rate:.1f} BPM" if report.average_heart_rate is not None else 'N/A'),
        ('HR Variability', f"{report.heart_rate_variability:.2f}" if report.heart_rate_variability is not None else 'N/A'),
        ('Rhythm Stability', rhythm_stability),
        ('Monitoring Time', f"{monitored_minutes:.1f} min ({usable_hr_readings} HR-usable)")
    ]
    col_w = content_w / 3
    for idx, (label, value) in enumerate(metrics):
        col = idx % 3
        row = idx // 3
        cell_x = margin + col * col_w
        cell_y = y - 2 - row * (table_h / 2)
        pdf.setFillColor(colors.HexColor('#fafafa'))
        pdf.rect(cell_x + 0.8, cell_y - (table_h / 2) + 1.2, col_w - 1.6, (table_h / 2) - 2.4, stroke=0, fill=1)
        pdf.setFillColor(colors.HexColor('#6f6f6f'))
        pdf.setFont('Helvetica', 7.9)
        pdf.drawString(cell_x + 6, cell_y - 11, label)
        pdf.setFillColor(colors.HexColor('#111111'))
        pdf.setFont('Helvetica-Bold', 9.8)
        pdf.drawString(cell_x + 6, cell_y - 24, value)
    y -= (table_h + 8)

    waveform_path = _generate_waveform_image(ecg_waveform)
    try:
        if waveform_path:
            if y < 95 * mm:
                pdf.showPage()
                y = _draw_header(pdf, width, height, margin, report, patient)

            y = _draw_section_title(pdf, 'ECG Waveform Analysis', margin, y, content_w)
            image_width = content_w - 10
            image_height = 56 * mm
            panel_h = image_height + 14
            pdf.setStrokeColor(colors.HexColor('#d5d5d5'))
            pdf.roundRect(margin, y - panel_h, content_w, panel_h, 3, stroke=1, fill=0)
            pdf.drawImage(
                waveform_path,
                margin + 5,
                y - panel_h + 6,
                width=image_width,
                height=image_height,
                preserveAspectRatio=True
            )
            y -= (panel_h + 8)
        else:
            y = _draw_section_title(pdf, 'ECG Waveform Analysis', margin, y, content_w)
            y = _draw_wrapped_text(
                pdf,
                'No waveform was available in the selected period. Ensure at least one uploaded ECG reading exists.',
                margin + 4,
                y - 4,
                content_w - 8
            )
    finally:
        if waveform_path and os.path.isfile(waveform_path):
            os.remove(waveform_path)

    if y < 42 * mm:
        pdf.showPage()
        y = _draw_header(pdf, width, height, margin, report, patient)

    y = _draw_section_title(pdf, 'Clinical Summary', margin, y, content_w)
    pdf.setStrokeColor(colors.HexColor('#d5d5d5'))
    pdf.setFillColor(colors.HexColor('#222222'))
    pdf.setFont('Helvetica', 10)
    summary_lines = _wrap_text_lines(pdf, report.summary or 'N/A', content_w - 12)
    summary_box_h = max(15 * mm, (len(summary_lines) * 11) + 10)
    pdf.roundRect(margin, y - summary_box_h, content_w, summary_box_h, 3, stroke=1, fill=0)
    _draw_wrapped_text(pdf, report.summary or 'N/A', margin + 6, y - 13, content_w - 12, line_height=11)
    y -= (summary_box_h + 8)

    y = _draw_section_title(pdf, 'Recommendations', margin, y, content_w)
    pdf.setFont('Helvetica-Bold', 10)
    rec_lines = _wrap_text_lines(pdf, report.recommendations or 'N/A', content_w - 12)
    rec_box_h = max(16 * mm, (len(rec_lines) * 11) + 10)
    pdf.setFillColor(colors.HexColor('#fff8f1'))
    pdf.setStrokeColor(colors.HexColor('#e3c58f'))
    pdf.roundRect(margin, y - rec_box_h, content_w, rec_box_h, 3, stroke=1, fill=1)
    pdf.setFillColor(colors.HexColor('#222222'))
    _draw_wrapped_text(pdf, report.recommendations or 'N/A', margin + 6, y - 13, content_w - 12, line_height=11)
    y -= (rec_box_h + 8)

    if y < 30 * mm:
        pdf.showPage()
        y = _draw_header(pdf, width, height, margin, report, patient)

    pdf.setFont('Helvetica-Oblique', 9)
    pdf.setFillColor(colors.HexColor('#555555'))
    disclaimer = (
        'Disclaimer: This automatically generated report is intended for clinical support only and '
        'must not be used as a standalone diagnosis.'
    )
    _draw_wrapped_text(pdf, disclaimer, margin, y, content_w, line_height=10)

    _draw_footer(pdf, width, margin)

    pdf.save()
    return file_path


with app.app_context():
    ensure_runtime_initialized()


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=config.DEBUG, use_reloader=False)
