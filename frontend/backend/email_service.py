"""Email service for sending alerts and reports."""
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication
import logging
from datetime import datetime
import os

logger = logging.getLogger(__name__)


class EmailService:
    """Service for sending emails."""
    
    def __init__(self, config):
        """Initialize email service.
        
        Args:
            config: Flask config object with email settings
        """
        self.server = config.MAIL_SERVER
        self.port = config.MAIL_PORT
        self.use_tls = config.MAIL_USE_TLS
        self.use_ssl = getattr(config, 'MAIL_USE_SSL', False)
        self.timeout = getattr(config, 'MAIL_TIMEOUT', 15)
        self.username = config.MAIL_USERNAME
        self.password = config.MAIL_PASSWORD
        self.sender = config.MAIL_DEFAULT_SENDER
        self.default_to = getattr(config, 'MAIL_DEFAULT_TO', None)
        self.enabled = bool(self.server and self.sender)
        self.last_error = None

        self._load_json_config(getattr(config, 'MAIL_CONFIG_PATH', None), config)
        self._normalize_sender_fallback()

    def _load_json_config(self, explicit_path, config):
        """Optionally load SMTP settings from a JSON file.

        Priority:
        1) MAIL_CONFIG_PATH env value
        2) backend/config.json (if present)
        3) project_root/config.json (if present)
        """
        candidates = []
        if explicit_path:
            candidates.append(explicit_path)

        backend_default = os.path.join(os.path.dirname(__file__), 'config.json')
        candidates.append(backend_default)

        project_root = getattr(config, 'PROJECT_ROOT', None)
        if project_root:
            candidates.append(os.path.join(project_root, 'config.json'))

        cfg_path = next((p for p in candidates if p and os.path.isfile(p)), None)
        if not cfg_path:
            return

        try:
            with open(cfg_path, 'r', encoding='utf-8') as handle:
                data = json.load(handle)
            smtp = data.get('smtp', {})
            if not smtp:
                return

            self.server = smtp.get('host', self.server)
            self.port = int(smtp.get('port', self.port) or self.port)
            self.username = smtp.get('username', self.username)
            self.password = smtp.get('password', self.password)
            self.sender = smtp.get('from', self.sender)
            self.default_to = smtp.get('to', self.default_to)
            self.use_tls = bool(smtp.get('tls', self.use_tls))
            self.use_ssl = bool(smtp.get('ssl', self.use_ssl))
            self.enabled = bool(self.server and self.sender)
            logger.info(f"Loaded SMTP settings from JSON config: {cfg_path}")
        except Exception as e:
            logger.warning(f"Could not load SMTP config from {cfg_path}: {str(e)}")

    def _normalize_recipients(self, recipient):
        """Normalize recipient input into a non-empty list."""
        target = recipient if recipient else self.default_to
        if not target:
            return []
        if isinstance(target, str):
            return [addr.strip() for addr in target.split(',') if addr.strip()]
        if isinstance(target, list):
            return [addr for addr in target if addr]
        return []

    def _sender_is_placeholder(self):
        """Detect default placeholder senders that should not be used in production."""
        sender = (self.sender or '').strip().lower()
        return sender in {'noreply@ecgmonitor.com', 'noreply@example.com', ''}

    def _server_likely_requires_auth(self):
        """Heuristic for SMTP hosts that usually require authenticated relay."""
        host = (self.server or '').strip().lower()
        return any(token in host for token in ('gmail', 'outlook', 'office365', 'yahoo', 'zoho'))

    def _normalize_sender_fallback(self):
        """If sender is still a placeholder but username exists, use username as sender."""
        if self._sender_is_placeholder() and self.username:
            self.sender = self.username
            self.enabled = bool(self.server and self.sender)

    def validate_settings(self):
        """Return structured configuration validation without network calls."""
        issues = []
        if not self.server:
            issues.append('MAIL_SERVER is missing')
        if not self.port:
            issues.append('MAIL_PORT is missing')
        if not self.sender:
            issues.append('MAIL_DEFAULT_SENDER is missing')
        if self._sender_is_placeholder():
            issues.append('MAIL_DEFAULT_SENDER uses a placeholder address')

        if self._server_likely_requires_auth() and not (self.username and self.password):
            issues.append('MAIL_USERNAME/MAIL_PASSWORD missing for authenticated SMTP provider')

        # SMTP auth is optional for servers that allow unauthenticated relay on trusted networks.
        if bool(self.username) ^ bool(self.password):
            issues.append('MAIL_USERNAME and MAIL_PASSWORD must both be set or both be empty')

        return {
            'enabled': bool(self.enabled),
            'ready': len(issues) == 0,
            'server': self.server,
            'port': int(self.port) if self.port else None,
            'tls': bool(self.use_tls),
            'ssl': bool(self.use_ssl),
            'sender': self.sender,
            'default_to': self.default_to,
            'issues': issues,
            'last_error': self.last_error,
        }

    def verify_connection(self):
        """Probe SMTP connectivity and login without sending an email."""
        status = self.validate_settings()
        if not status['ready']:
            status['verified'] = False
            return status

        try:
            smtp_cls = smtplib.SMTP_SSL if self.use_ssl else smtplib.SMTP
            with smtp_cls(self.server, self.port, timeout=self.timeout) as server:
                server.ehlo()
                if not self.use_ssl and self.use_tls:
                    server.starttls()
                    server.ehlo()
                server.login(self.username, self.password)
            status['verified'] = True
            status['verification_message'] = 'SMTP connection and authentication succeeded'
            self.last_error = None
            return status
        except Exception as exc:
            self.last_error = str(exc)
            status['verified'] = False
            status['verification_message'] = f'SMTP verification failed: {self.last_error}'
            status['last_error'] = self.last_error
            return status
    
    def send_email(self, recipient, subject, body, html=False, attachments=None):
        """Send an email.
        
        Args:
            recipient: Email address or list of addresses
            subject: Email subject
            body: Email body
            html: Whether body is HTML (default False)
            attachments: List of file paths to attach
            
        Returns:
            True if successful, False otherwise
        """
        if not self.enabled:
            logger.warning("Email service not configured (missing server/from settings)")
            self.last_error = 'Email service not configured (missing server/from settings)'
            return False
        
        try:
            # Create message
            msg = MIMEMultipart('mixed')
            msg['Subject'] = subject
            msg['From'] = self.sender
            
            # Handle recipient list
            recipients = self._normalize_recipients(recipient)
            if not recipients:
                logger.warning("Email not sent: no recipients provided")
                return False
            msg['To'] = ', '.join(recipients)
            
            # Add body
            alt = MIMEMultipart('alternative')
            if html:
                part = MIMEText(body, 'html')
            else:
                part = MIMEText(body, 'plain')
            alt.attach(part)
            msg.attach(alt)
            
            # Add attachments
            if attachments:
                for file_path in attachments:
                    if file_path and os.path.exists(file_path):
                        self._attach_file(msg, file_path)
            
            # Send email
            smtp_cls = smtplib.SMTP_SSL if self.use_ssl else smtplib.SMTP
            with smtp_cls(self.server, self.port, timeout=self.timeout) as server:
                server.ehlo()
                if not self.use_ssl and self.use_tls:
                    server.starttls()
                    server.ehlo()
                if self.username and self.password:
                    server.login(self.username, self.password)
                server.send_message(msg)
            
            logger.info(f"Email sent to {recipients}: {subject}")
            self.last_error = None
            return True
            
        except Exception as e:
            logger.error(f"Failed to send email: {str(e)}")
            self.last_error = str(e)
            return False
    
    def _attach_file(self, msg, file_path):
        """Attach a file to email message.
        
        Args:
            msg: MIMEMultipart message
            file_path: Path to file
        """
        try:
            filename = os.path.basename(file_path)
            
            with open(file_path, 'rb') as attachment:
                part = MIMEApplication(attachment.read())
                part.add_header('Content-Disposition', 'attachment', filename=filename)
                msg.attach(part)
        except Exception as e:
            logger.error(f"Failed to attach file {file_path}: {str(e)}")
    
    def send_anomaly_alert(self, patient_email, patient_name, reading_info):
        """Send anomaly detection alert email.
        
        Args:
            patient_email: Patient email address
            patient_name: Patient name
            reading_info: Dictionary with reading details
            
        Returns:
            True if successful
        """
        subject = f"⚠️ Cardiac Anomaly Detected - Action Required"
        
        timestamp = reading_info.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        heart_rate = reading_info.get('heart_rate', 'N/A')
        hr_source = (reading_info.get('heart_rate_source') or 'ecg').upper()
        anomaly_type = (reading_info.get('anomaly_type') or 'anomaly').replace('_', ' ').title()
        
        body = f"""
Dear {patient_name},

A cardiac anomaly has been detected in your ECG reading.

Reading Details:
- Timestamp: {timestamp}
- Classification: {anomaly_type}
- Heart Rate: {heart_rate} BPM
- Heart Rate Source: {hr_source}

IMPORTANT: If you experience any symptoms such as chest pain, shortness of breath, 
or dizziness, please seek medical attention immediately or call emergency services.

Please review this in the patient app or contact your healthcare provider.

Best regards,
ECG Monitoring System
"""
        
        return self.send_email(patient_email, subject, body)
    
    def send_admin_alert(self, admin_email, patient_info, reading_info):
        """Send alert to admin about patient anomaly.
        
        Args:
            admin_email: Admin email address
            patient_info: Dictionary with patient details
            reading_info: Dictionary with reading details
            
        Returns:
            True if successful
        """
        subject = f"🚨 ALERT: Anomaly Detected - Patient {patient_info.get('patient_id')}"
        
        timestamp = reading_info.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        heart_rate = reading_info.get('heart_rate', 'N/A')
        hr_source = (reading_info.get('heart_rate_source') or 'ecg').upper()
        anomaly_type = (reading_info.get('anomaly_type') or 'anomaly').replace('_', ' ').title()
        
        body = f"""
ANOMALY ALERT

Patient Information:
- Name: {patient_info.get('name', 'N/A')}
- Patient ID: {patient_info.get('patient_id', 'N/A')}
- Age: {patient_info.get('age', 'N/A')}
- Contact: {patient_info.get('email', 'N/A')}

Reading Information:
- Timestamp: {timestamp}
- Classification: {anomaly_type}
- Heart Rate: {heart_rate} BPM
- Heart Rate Source: {hr_source}
- Device ID: {reading_info.get('device_id', 'N/A')}

Action Required:
Please log into the admin dashboard to review this alert and take appropriate action.

---
ECG Monitoring System
"""
        
        return self.send_email(admin_email, subject, body)
    
    def send_report_email(self, recipient_email, patient_name, report_data=None, report_path=None):
        """Send patient report via email.
        
        Args:
            recipient_email: Email address
            patient_name: Patient name
            report_data: Optional dictionary with report metrics
            report_path: Path to report file
            
        Returns:
            True if successful
        """
        subject = f"Your ECG Health Report - {datetime.now().strftime('%B %d, %Y')}"

        report_data = report_data or {}
        report_type = report_data.get('report_type', 'manual')
        period_start = report_data.get('period_start', 'N/A')
        period_end = report_data.get('period_end', 'N/A')
        total_readings = report_data.get('total_readings', 0)
        anomalies = report_data.get('anomalies_detected', 0)
        avg_hr = report_data.get('average_heart_rate', 0)
        summary = report_data.get('summary') or 'No additional summary available.'
        recommendations = report_data.get('recommendations') or 'Follow up with your healthcare provider if needed.'
        
        body = f"""
Dear {patient_name},

Your ECG health report has been generated.

Report Details:
- Type: {report_type}
- Period: {period_start} to {period_end}
- Total Readings: {total_readings}
- Anomalies Detected: {anomalies}
- Average Heart Rate: {avg_hr if avg_hr is not None else 'N/A'} BPM

Summary:
{summary}

Recommendations:
{recommendations}

Please review it carefully and contact your healthcare provider if you have any concerns.

Best regards,
ECG Monitoring System
"""
        
        attachments = [report_path] if report_path and os.path.exists(report_path) else None
        return self.send_email(recipient_email, subject, body, attachments=attachments)
    
    def send_weekly_summary(self, patient_email, patient_name, summary_data):
        """Send weekly summary email.
        
        Args:
            patient_email: Patient email address
            patient_name: Patient name
            summary_data: Dictionary with summary statistics
            
        Returns:
            True if successful
        """
        subject = f"Your Weekly ECG Summary - Week of {datetime.now().strftime('%b %d')}"
        
        anomalies = summary_data.get('anomalies', 0)
        total_readings = summary_data.get('total_readings', 0)
        avg_hr = summary_data.get('avg_heart_rate', 0)
        
        body = f"""
Dear {patient_name},

Here's your weekly ECG summary:

Total Readings: {total_readings}
Anomalies Detected: {anomalies}
Average Heart Rate: {avg_hr:.0f} BPM

Status: {'Normal' if anomalies == 0 else 'Review Recommended'}

For detailed analysis, please check the patient app.

Best regards,
ECG Monitoring System
"""
        
        return self.send_email(patient_email, subject, body)
