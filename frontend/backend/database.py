"""Database models and initialization."""
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime, timedelta, timezone
import json

db = SQLAlchemy()

IST_TZ = timezone(timedelta(hours=5, minutes=30))


def to_ist_datetime(dt):
    """Convert stored UTC datetime (naive or aware) to IST-aware datetime."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST_TZ)


def to_ist_iso(dt):
    """Return ISO-8601 timestamp in IST (+05:30)."""
    ist_dt = to_ist_datetime(dt)
    return ist_dt.isoformat() if ist_dt is not None else None


class Patient(db.Model):
    """Patient model for storing patient information."""
    __tablename__ = 'patients'
    
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.String(50), unique=True, nullable=False, index=True)
    name = db.Column(db.String(255), nullable=False)
    age = db.Column(db.Integer)
    gender = db.Column(db.String(10))
    email = db.Column(db.String(255), nullable=False)
    phone = db.Column(db.String(20))
    medical_history = db.Column(db.Text)
    emergency_contact = db.Column(db.String(255))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    readings = db.relationship('ECGReading', backref='patient', lazy=True, cascade='all, delete-orphan')
    alerts = db.relationship('Alert', backref='patient', lazy=True, cascade='all, delete-orphan')
    
    def to_dict(self):
        return {
            'id': self.id,
            'patient_id': self.patient_id,
            'name': self.name,
            'age': self.age,
            'gender': self.gender,
            'email': self.email,
            'phone': self.phone,
            'medical_history': self.medical_history,
            'emergency_contact': self.emergency_contact,
            'created_at': to_ist_iso(self.created_at),
            'updated_at': to_ist_iso(self.updated_at)
        }


class ECGReading(db.Model):
    """ECG reading model for storing ECG data and predictions."""
    __tablename__ = 'ecg_readings'
    
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey('patients.id'), nullable=False, index=True)
    reading_timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # ECG Data - store as JSON
    ecg_data = db.Column(db.Text, nullable=False)  # JSON array of ECG values
    sampling_rate = db.Column(db.Integer, default=250)
    duration_seconds = db.Column(db.Float)
    
    # Model Predictions
    anomaly_detected = db.Column(db.Boolean, default=False, index=True)
    anomaly_confidence = db.Column(db.Float)  # 0-1 confidence score
    model_used = db.Column(db.String(255))  # e.g., 'ecg_transformer_model.h5'
    
    # Additional metrics
    heart_rate = db.Column(db.Float)
    bpm = db.Column(db.Float)
    
    # Metadata
    device_id = db.Column(db.String(100))
    location = db.Column(db.String(255))
    notes = db.Column(db.Text)
    
    processed_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'patient_id': self.patient_id,
            'reading_timestamp': to_ist_iso(self.reading_timestamp),
            'anomaly_detected': self.anomaly_detected,
            'anomaly_confidence': self.anomaly_confidence,
            'model_used': self.model_used,
            'heart_rate': self.heart_rate,
            'bpm': self.bpm,
            'device_id': self.device_id,
            'location': self.location,
            'processed_at': to_ist_iso(self.processed_at)
        }


class PPGReading(db.Model):
    """PPG reading model for storing PPG windows and extracted heart rate."""
    __tablename__ = 'ppg_readings'

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey('patients.id'), nullable=False, index=True)
    ecg_reading_id = db.Column(db.Integer, db.ForeignKey('ecg_readings.id'), nullable=True, index=True)
    reading_timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)

    ppg_data = db.Column(db.Text, nullable=False)  # JSON array of PPG values
    sampling_rate = db.Column(db.Integer, default=125)
    duration_seconds = db.Column(db.Float)
    bpm_estimated = db.Column(db.Float)

    source = db.Column(db.String(50), default='device')  # device/simulated/upload
    processed_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'patient_id': self.patient_id,
            'ecg_reading_id': self.ecg_reading_id,
            'reading_timestamp': to_ist_iso(self.reading_timestamp),
            'sampling_rate': self.sampling_rate,
            'duration_seconds': self.duration_seconds,
            'bpm_estimated': self.bpm_estimated,
            'source': self.source,
            'processed_at': to_ist_iso(self.processed_at),
        }


class Alert(db.Model):
    """Alert model for storing anomaly alerts."""
    __tablename__ = 'alerts'
    
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey('patients.id'), nullable=False, index=True)
    reading_id = db.Column(db.Integer, db.ForeignKey('ecg_readings.id'), nullable=True)
    
    alert_type = db.Column(db.String(50), nullable=False)  # 'anomaly', 'high_hr', 'low_hr', etc.
    severity = db.Column(db.String(20), default='medium')  # 'low', 'medium', 'high', 'critical'
    message = db.Column(db.Text, nullable=False)
    
    email_sent = db.Column(db.Boolean, default=False)
    app_notification_sent = db.Column(db.Boolean, default=False)
    acknowledged = db.Column(db.Boolean, default=False)
    acknowledged_at = db.Column(db.DateTime)
    acknowledged_by = db.Column(db.String(255))
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'patient_id': self.patient_id,
            'reading_id': self.reading_id,
            'alert_type': self.alert_type,
            'severity': self.severity,
            'message': self.message,
            'email_sent': self.email_sent,
            'app_notification_sent': self.app_notification_sent,
            'acknowledged': self.acknowledged,
            'created_at': to_ist_iso(self.created_at),
            'updated_at': to_ist_iso(self.updated_at)
        }


class Report(db.Model):
    """Patient health report model."""
    __tablename__ = 'reports'
    
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey('patients.id'), nullable=False, index=True)
    
    report_type = db.Column(db.String(50), nullable=False)  # 'daily', 'weekly', 'monthly', 'manual'
    period_start = db.Column(db.DateTime, nullable=False)
    period_end = db.Column(db.DateTime, nullable=False)
    
    total_readings = db.Column(db.Integer, default=0)
    anomalies_detected = db.Column(db.Integer, default=0)
    average_heart_rate = db.Column(db.Float)
    heart_rate_variability = db.Column(db.Float)
    
    summary = db.Column(db.Text)
    recommendations = db.Column(db.Text)
    
    file_path = db.Column(db.String(500))  # Path to PDF or document
    generated_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'patient_id': self.patient_id,
            'report_type': self.report_type,
            'period_start': to_ist_iso(self.period_start),
            'period_end': to_ist_iso(self.period_end),
            'total_readings': self.total_readings,
            'anomalies_detected': self.anomalies_detected,
            'average_heart_rate': self.average_heart_rate,
            'summary': self.summary,
            'file_path': self.file_path,
            'generated_at': to_ist_iso(self.generated_at)
        }
