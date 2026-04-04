import requests

base = "http://127.0.0.1:5000/api"
patients = requests.get(f"{base}/patients", timeout=5).json()
patient = next((p for p in patients if p.get("patient_id") == "IN013"), None)
print("patient", patient["id"] if patient else None)
if patient:
    readings = requests.get(f"{base}/patients/{patient['id']}/readings", timeout=10).json()
    print("readings", len(readings))
    if readings:
        latest = readings[0]
        print(
            "latest",
            {
                "heart_rate": latest.get("heart_rate"),
                "heart_rate_source": latest.get("heart_rate_source"),
                "anomaly_type": latest.get("anomaly_type"),
                "anomaly_detected": latest.get("anomaly_detected"),
            },
        )
