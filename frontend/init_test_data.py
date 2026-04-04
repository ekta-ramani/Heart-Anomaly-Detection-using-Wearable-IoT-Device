"""Initialize and populate realistic demo data into the database."""
import os
import random
import time
import requests
import numpy as np

API_BASE_URL = "http://localhost:5000/api"
REQ_TIMEOUT = 20
SEED = 20260330
READINGS_PER_PATIENT = 14
MAX_DATASET_SAMPLES = 600
DEMO_MODEL_THRESHOLD = 0.18
ANOMALY_FOCUSED_IDS = {'IN011', 'IN012', 'IN013', 'IN014'}

random.seed(SEED)
np.random.seed(SEED)


def indian_demo_patients():
    """Return Indian patient profiles for demo."""
    return [
        {'patient_id': 'IN001', 'name': 'Aarav Sharma', 'age': 42, 'gender': 'Male', 'email': 'aarav.sharma.demo@ecgcare.in', 'phone': '+91-9810010001', 'medical_history': 'Hypertension, mild dyslipidemia', 'emergency_contact': 'Ritika Sharma (+91-9810011001)'},
        {'patient_id': 'IN002', 'name': 'Ananya Iyer', 'age': 36, 'gender': 'Female', 'email': 'ananya.iyer.demo@ecgcare.in', 'phone': '+91-9810010002', 'medical_history': 'Gestational hypertension history', 'emergency_contact': 'S. Iyer (+91-9810011002)'},
        {'patient_id': 'IN003', 'name': 'Vihaan Patel', 'age': 51, 'gender': 'Male', 'email': 'vihaan.patel.demo@ecgcare.in', 'phone': '+91-9810010003', 'medical_history': 'Type 2 diabetes, obesity', 'emergency_contact': 'Nisha Patel (+91-9810011003)'},
        {'patient_id': 'IN004', 'name': 'Diya Nair', 'age': 29, 'gender': 'Female', 'email': 'diya.nair.demo@ecgcare.in', 'phone': '+91-9810010004', 'medical_history': 'No prior cardiac illness', 'emergency_contact': 'Arun Nair (+91-9810011004)'},
        {'patient_id': 'IN005', 'name': 'Kabir Singh', 'age': 57, 'gender': 'Male', 'email': 'kabir.singh.demo@ecgcare.in', 'phone': '+91-9810010005', 'medical_history': 'Previous stent (2022), hypertension', 'emergency_contact': 'Meera Singh (+91-9810011005)'},
        {'patient_id': 'IN006', 'name': 'Ishita Das', 'age': 47, 'gender': 'Female', 'email': 'ishita.das.demo@ecgcare.in', 'phone': '+91-9810010006', 'medical_history': 'Hypothyroidism, occasional palpitations', 'emergency_contact': 'R. Das (+91-9810011006)'},
        {'patient_id': 'IN007', 'name': 'Reyansh Gupta', 'age': 62, 'gender': 'Male', 'email': 'reyansh.gupta.demo@ecgcare.in', 'phone': '+91-9810010007', 'medical_history': 'Coronary artery disease', 'emergency_contact': 'Aditi Gupta (+91-9810011007)'},
        {'patient_id': 'IN008', 'name': 'Saanvi Kulkarni', 'age': 33, 'gender': 'Female', 'email': 'saanvi.kulkarni.demo@ecgcare.in', 'phone': '+91-9810010008', 'medical_history': 'Mild anxiety, episodic tachycardia', 'emergency_contact': 'P. Kulkarni (+91-9810011008)'},
        {'patient_id': 'IN009', 'name': 'Arjun Menon', 'age': 44, 'gender': 'Male', 'email': 'arjun.menon.demo@ecgcare.in', 'phone': '+91-9810010009', 'medical_history': 'Smoker, borderline hypertension', 'emergency_contact': 'Leena Menon (+91-9810011009)'},
        {'patient_id': 'IN010', 'name': 'Myra Verma', 'age': 40, 'gender': 'Female', 'email': 'myra.verma.demo@ecgcare.in', 'phone': '+91-9810010010', 'medical_history': 'Family history of arrhythmia', 'emergency_contact': 'Rahul Verma (+91-9810011010)'},
        {'patient_id': 'IN011', 'name': 'Advait Joshi', 'age': 55, 'gender': 'Male', 'email': 'advait.joshi.demo@ecgcare.in', 'phone': '+91-9810010011', 'medical_history': 'Hyperlipidemia, sedentary lifestyle', 'emergency_contact': 'Sneha Joshi (+91-9810011011)'},
        {'patient_id': 'IN012', 'name': 'Kiara Bhatia', 'age': 31, 'gender': 'Female', 'email': 'kiara.bhatia.demo@ecgcare.in', 'phone': '+91-9810010012', 'medical_history': 'Post-viral fatigue', 'emergency_contact': 'Vikram Bhatia (+91-9810011012)'},
        {'patient_id': 'IN013', 'name': 'Rudra Chawla', 'age': 61, 'gender': 'Male', 'email': 'rudra.chawla.demo@ecgcare.in', 'phone': '+91-9810010013', 'medical_history': 'Known atrial fibrillation episodes', 'emergency_contact': 'Neha Chawla (+91-9810011013)'},
        {'patient_id': 'IN014', 'name': 'Tara Banerjee', 'age': 48, 'gender': 'Female', 'email': 'tara.banerjee.demo@ecgcare.in', 'phone': '+91-9810010014', 'medical_history': 'Frequent palpitations, prior SVT evaluation', 'emergency_contact': 'S. Banerjee (+91-9810011014)'}
    ]


def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_dataset_samples(max_samples=MAX_DATASET_SAMPLES):
    """Load ECG samples from local X.npy/Y.npy for realistic demo data."""
    x_path = os.path.join(project_root(), 'X.npy')
    y_path = os.path.join(project_root(), 'Y.npy')
    if not (os.path.exists(x_path) and os.path.exists(y_path)):
        print('Dataset files X.npy/Y.npy not found, synthetic fallback will be used')
        return []

    x = np.load(x_path, allow_pickle=True)
    y = np.load(y_path, allow_pickle=True)
    total = min(len(x), len(y), max_samples)

    samples = []
    for i in range(total):
        signal = np.asarray(x[i]).astype(float).flatten().tolist()
        label = int(float(np.asarray(y[i]).flatten()[0]))
        if len(signal) < 300:
            continue
        samples.append({'ecg': signal, 'label': label})

    random.shuffle(samples)
    print(f'Loaded {len(samples)} dataset-backed ECG samples')
    return samples


def generate_synthetic_ecg(duration_sec=10, sampling_rate=250, anomaly=False):
    """Generate fallback synthetic ECG when dataset samples are insufficient."""
    t = np.linspace(0, duration_sec, int(duration_sec * sampling_rate))
    ecg = np.zeros_like(t)
    for i in range(0, len(t), int(sampling_rate * random.uniform(0.72, 0.92))):
        if i + 50 < len(t):
            qrs_shape = np.sin(np.linspace(0, np.pi, 50))
            ecg[i:i + 50] += qrs_shape * random.uniform(1.6, 2.4)
    ecg += np.random.normal(0, 0.12, len(ecg))
    if anomaly:
        idx = random.randint(len(ecg) // 3, max(len(ecg) - 120, len(ecg) // 3 + 1))
        ecg[idx:idx + 60] *= random.uniform(2.2, 3.4)
    return ecg.tolist()


def derive_ppg_from_ecg(ecg_data, ecg_fs=250, ppg_fs=125):
    """Derive a smooth demo PPG-like waveform from ECG for fused backend testing."""
    signal = np.asarray(ecg_data, dtype=np.float32).flatten()
    if signal.size == 0:
        return []

    # Envelope + light pulse-like smoothing for demo signal synthesis.
    normalized = (signal - np.mean(signal)) / (np.std(signal) + 1e-6)
    envelope = np.abs(normalized)
    kernel = np.ones(9, dtype=np.float32) / 9.0
    smooth = np.convolve(envelope, kernel, mode='same')

    step = max(1, int(round(float(ecg_fs) / float(ppg_fs))))
    down = smooth[::step]
    noise = np.random.normal(0, 0.02, down.shape[0]).astype(np.float32)
    ppg = np.clip(down + noise, a_min=-2.0, a_max=2.0)
    return ppg.tolist()


def api_get(path):
    last_err = None
    for _ in range(3):
        try:
            return requests.get(f"{API_BASE_URL}{path}", timeout=REQ_TIMEOUT)
        except requests.RequestException as err:
            last_err = err
            time.sleep(1)
    raise last_err


def api_post(path, payload):
    last_err = None
    for _ in range(3):
        try:
            return requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=REQ_TIMEOUT)
        except requests.RequestException as err:
            last_err = err
            time.sleep(1)
    raise last_err


def configure_demo_threshold(threshold=DEMO_MODEL_THRESHOLD):
    """Set model threshold lower for demo so anomaly cases are visible."""
    print(f'\nConfiguring demo threshold to {threshold:.2f}...')
    models_resp = api_get('/models')
    if models_resp.status_code != 200:
        print(f'- Could not fetch model info: {models_resp.status_code}')
        return

    model_name = models_resp.json().get('current_model')
    if not model_name:
        print('- No current model selected, skipping threshold setup')
        return

    select_resp = api_post(f"/models/{model_name}/select", {'threshold': float(threshold)})
    if select_resp.status_code == 200:
        print(f'+ Model threshold set: {model_name} -> {threshold:.2f}')
    else:
        print(f'- Threshold update failed: {select_resp.status_code} {select_resp.text}')


def create_test_patients():
    """Create Indian demo patients and return all patients from API."""
    print('\nCreating Indian demo patients...')
    existing = api_get('/patients')
    existing_ids = set()
    if existing.status_code == 200:
        existing_ids = {p.get('patient_id') for p in existing.json()}

    created = 0
    skipped = 0
    for patient in indian_demo_patients():
        if patient['patient_id'] in existing_ids:
            skipped += 1
            continue
        response = api_post('/patients', patient)
        if response.status_code == 201:
            created += 1
            print(f"+ Added patient: {patient['name']}")
        else:
            print(f"- Could not add {patient['name']}: {response.text}")

    latest = api_get('/patients')
    all_patients = latest.json() if latest.status_code == 200 else []
    indian_patients = [p for p in all_patients if str(p.get('patient_id', '')).startswith('IN')]
    print(f'Patient seed complete: created={created}, skipped_existing={skipped}, indian_total={len(indian_patients)}')
    return indian_patients


def upload_test_readings(patients):
    """Upload many realistic readings from dataset across demo patients."""
    print('\nUploading ECG readings for demo scale...')
    if not patients:
        print('No patients available to seed readings')
        return

    dataset_samples = load_dataset_samples()
    total_uploaded = 0
    failures = 0
    total_anomalies = 0
    anomaly_samples = [s for s in dataset_samples if s.get('label') == 1]
    normal_samples = [s for s in dataset_samples if s.get('label') == 0]

    for patient in patients:
        patient_id = patient['id']
        patient_code = str(patient.get('patient_id', ''))
        patient_name = patient['name']
        anomaly_focus = patient_code in ANOMALY_FOCUSED_IDS
        anomaly_target = 4 if anomaly_focus else 1
        detected_anomalies = 0

        for idx in range(READINGS_PER_PATIENT):
            if dataset_samples and (normal_samples or anomaly_samples):
                if anomaly_focus and anomaly_samples and (idx % 3 == 0):
                    sample = anomaly_samples[(total_uploaded + idx) % len(anomaly_samples)]
                elif normal_samples:
                    sample = normal_samples[(total_uploaded + idx) % len(normal_samples)]
                else:
                    sample = dataset_samples[(total_uploaded + idx) % len(dataset_samples)]

                ecg_data = sample['ecg']
                source_note = 'dataset anomalous candidate' if sample['label'] == 1 else 'dataset normal sample'
            else:
                anomaly = anomaly_focus and (idx % 2 == 0)
                ecg_data = generate_synthetic_ecg(anomaly=anomaly)
                source_note = 'synthetic anomalous sample' if anomaly else 'synthetic normal sample'

            payload = {
                'patient_id': patient_id,
                'ecg_data': ecg_data,
                'ppg_data': derive_ppg_from_ecg(ecg_data, ecg_fs=250, ppg_fs=125),
                'sampling_rate': 250,
                'ppg_sampling_rate': 125,
                'ppg_source': 'derived_demo',
                'device_id': f"ESP32-IN-{patient_id:03d}",
                'location': random.choice(['Home - Delhi', 'Home - Mumbai', 'Clinic - Bengaluru', 'Clinic - Hyderabad']),
                'notes': f"Demo seed: {source_note}"
            }

            try:
                resp = api_post('/readings', payload)
                if resp.status_code == 201:
                    total_uploaded += 1
                    try:
                        resp_json = resp.json()
                    except ValueError:
                        resp_json = {}
                    predicted_anomaly = bool(
                        resp_json.get('alert_created') or
                        (resp_json.get('prediction') or {}).get('anomaly')
                    )
                    if predicted_anomaly:
                        detected_anomalies += 1
                        total_anomalies += 1
                else:
                    failures += 1
            except requests.RequestException:
                failures += 1

        extra_attempts = 0
        while anomaly_focus and detected_anomalies < anomaly_target and extra_attempts < 18:
            extra_attempts += 1
            if anomaly_samples:
                sample = anomaly_samples[(total_uploaded + extra_attempts) % len(anomaly_samples)]
                ecg_data = sample['ecg']
                source_note = 'dataset anomalous top-up'
            else:
                ecg_data = generate_synthetic_ecg(anomaly=True)
                source_note = 'synthetic anomalous top-up'

            payload = {
                'patient_id': patient_id,
                'ecg_data': ecg_data,
                'ppg_data': derive_ppg_from_ecg(ecg_data, ecg_fs=250, ppg_fs=125),
                'sampling_rate': 250,
                'ppg_sampling_rate': 125,
                'ppg_source': 'derived_demo',
                'device_id': f"ESP32-IN-{patient_id:03d}",
                'location': random.choice(['Home - Delhi', 'Home - Mumbai', 'Clinic - Bengaluru', 'Clinic - Hyderabad']),
                'notes': f"Demo seed: {source_note}"
            }
            try:
                resp = api_post('/readings', payload)
                if resp.status_code == 201:
                    total_uploaded += 1
                    resp_json = resp.json()
                    predicted_anomaly = bool(
                        resp_json.get('alert_created') or
                        (resp_json.get('prediction') or {}).get('anomaly')
                    )
                    if predicted_anomaly:
                        detected_anomalies += 1
                        total_anomalies += 1
                else:
                    failures += 1
            except requests.RequestException:
                failures += 1

        print(f"+ {patient_name}: anomalies_detected={detected_anomalies}, total_uploads_for_patient>={READINGS_PER_PATIENT}")

    print(f'Reading seed complete: uploaded={total_uploaded}, failed={failures}, anomalies_detected={total_anomalies}')


def generate_reports(patients):
    """Generate weekly reports for all demo patients without emailing during bulk seed."""
    print('\nGenerating weekly reports...')
    generated = 0
    for patient in patients:
        payload = {'report_type': 'weekly', 'send_email': False}
        try:
            resp = api_post(f"/patients/{patient['id']}/reports", payload)
            if resp.status_code == 201:
                generated += 1
        except requests.RequestException:
            continue
    print(f'Report seed complete: generated={generated}/{len(patients)}')


def main():
    """Main initialization entrypoint."""
    print('\n' + '=' * 64)
    print('ECG MONITORING - REALISTIC DEMO DATA SEED')
    print('=' * 64)
    print('\nChecking API health...')

    try:
        response = api_get('/health')
    except requests.ConnectionError:
        print('Cannot connect to backend. Start backend first: python frontend/backend/app.py')
        return

    if response.status_code != 200:
        print(f'Health check failed: {response.status_code} {response.text}')
        return

    print('API is healthy. Starting bulk seed...')
    configure_demo_threshold()
    patients = create_test_patients()
    upload_test_readings(patients)
    generate_reports(patients)

    print('\n' + '=' * 64)
    print('DEMO DATA INITIALIZATION COMPLETE')
    print('=' * 64)
    print('You can now open admin/patient apps and show realistic records immediately.')


if __name__ == '__main__':
    main()
