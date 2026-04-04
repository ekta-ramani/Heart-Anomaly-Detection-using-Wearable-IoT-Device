"""Realistic hardware-path simulator for ECG+PPG demo.

Features:
- Edge-first tiny model inference (TFLite/Keras) before any cloud call.
- Offline-first queue: keeps producing edge results when cloud is down.
- Cloud sync when online using existing /api/readings pipeline.
- Online cloud calibration hook to adapt threshold from streamed data.
- Customizable patient identity and physiological scenarios.

Example:
  python demo_hardware_simulator.py \
    --patient-code IN999 --name "Demo Patient" --email demo@example.com \
    --pattern normal:30,tachy:20,irregular:15,brady:20 --loop
"""

import argparse
import json
import math
import os
import random
import sys
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
import requests

try:
    import tensorflow as tf
except Exception:
    tf = None

def _candidate_data_roots() -> List[Path]:
    roots: List[Path] = []

    # Current working directory (script runs from repo root in dev).
    roots.append(Path.cwd())

    # Folder containing this module when running as script.
    try:
        roots.append(Path(__file__).resolve().parent)
    except Exception:
        pass

    # Executable path when running as a packaged app.
    exe_path = Path(sys.executable).resolve()
    roots.append(exe_path.parent)
    roots.append(exe_path.parent.parent)

    # PyInstaller one-file extraction dir, if available.
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))

    # Deduplicate while preserving order.
    seen = set()
    unique = []
    for r in roots:
        key = str(r).lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(r)
    return unique


def _resolve_existing_path(path_value: Optional[str]) -> Optional[str]:
    """Resolve a possibly-relative path against known runtime roots."""
    if not path_value:
        return None

    raw = Path(path_value)
    if raw.is_absolute() and raw.exists():
        return str(raw)

    for root in _candidate_data_roots():
        candidate = (root / raw).resolve()
        if candidate.exists():
            return str(candidate)

    return str(raw)


def _load_training_data():
    print("[INIT] Loading training ECG data for realistic demo...")
    last_error = None
    for root in _candidate_data_roots():
        x_path = root / "X.npy"
        y_upper = root / "Y.npy"
        y_lower = root / "y.npy"
        y_path = y_upper if y_upper.exists() else y_lower

        if not x_path.exists() or not y_path.exists():
            continue

        try:
            x = np.load(str(x_path))
            y = np.load(str(y_path))
            normal_idx = np.where(y == 0)[0]
            anomaly_idx = np.where(y == 1)[0]
            print(
                f"[INIT] Loaded data from {root}: "
                f"{len(normal_idx)} normal, {len(anomaly_idx)} anomaly"
            )
            return x, y, normal_idx, anomaly_idx, True
        except Exception as exc:
            last_error = exc

    print(f"[WARNING] Could not load training data, using synthetic waveforms: {last_error}")
    return None, None, None, None, False


TRAINING_X, TRAINING_Y, NORMAL_INDICES, ANOMALY_INDICES, USE_REAL_DATA = _load_training_data()


DEFAULT_BASE_URL = "http://127.0.0.1:5000/api"
DEFAULT_QUEUE_FILE = os.path.join("demo_device_queue", "pending_payloads.jsonl")


@dataclass
class Segment:
    name: str
    bpm: float
    anomaly_bias: float


class EdgeTinyInference:
    """Tiny model inference wrapper for edge-first decisions."""

    def __init__(self, model_path: Optional[str], threshold: float = 0.1):
        self.requested_model_path = model_path
        self.model_path = _resolve_existing_path(model_path)
        self.threshold = float(threshold)
        self.tflite_interpreter = None
        self.keras_model = None
        self.input_shape = None
        self.mode = "fallback"
        self._load()

    def _load(self) -> None:
        if not self.model_path:
            return
        if not os.path.isfile(self.model_path):
            return
        if tf is None:
            return

        lower = self.model_path.lower()
        if lower.endswith(".tflite"):
            self.tflite_interpreter = tf.lite.Interpreter(model_path=self.model_path)
            self.tflite_interpreter.allocate_tensors()
            inp = self.tflite_interpreter.get_input_details()[0]
            self.input_shape = tuple(inp["shape"])
            self.mode = "tflite"
        elif lower.endswith(".keras") or lower.endswith(".h5"):
            self.keras_model = tf.keras.models.load_model(self.model_path)
            shape = self.keras_model.input_shape
            if isinstance(shape, list):
                shape = shape[0]
            self.input_shape = tuple(shape)
            self.mode = "keras"

    def _target_steps(self) -> Optional[int]:
        if not self.input_shape or len(self.input_shape) < 2:
            return None
        steps = self.input_shape[1]
        if steps is None:
            return None
        return int(steps)

    def _normalize_window(self, arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float32).flatten()
        target = self._target_steps()
        if target is None or target <= 0 or arr.size == target:
            return arr

        mismatch = abs(arr.size - target) / float(target)
        if mismatch <= 0.20:
            if arr.size > target:
                start = (arr.size - target) // 2
                return arr[start:start + target]
            out = np.zeros((target,), dtype=np.float32)
            left = (target - arr.size) // 2
            out[left:left + arr.size] = arr
            return out

        src_x = np.linspace(0.0, 1.0, arr.size, dtype=np.float32)
        dst_x = np.linspace(0.0, 1.0, target, dtype=np.float32)
        return np.interp(dst_x, src_x, arr).astype(np.float32)

    def predict(self, ecg_window: List[float], fallback_bias: float = 0.08) -> Dict[str, float]:
        """Run tiny model if available; otherwise use waveform heuristic fallback."""
        arr = self._normalize_window(np.asarray(ecg_window, dtype=np.float32))
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        if std > 0:
            arr = (arr - mean) / std

        conf = None
        if self.tflite_interpreter is not None:
            inp = self.tflite_interpreter.get_input_details()[0]
            out = self.tflite_interpreter.get_output_details()[0]
            tensor = arr.reshape(1, -1, 1).astype(np.float32)

            # Respect quantization params for int8/uint8 edge models.
            in_scale, in_zero = inp.get("quantization", (0.0, 0))
            if inp["dtype"] in (np.int8, np.uint8) and in_scale not in (0.0, None):
                tensor = np.round(tensor / float(in_scale) + float(in_zero))
                if inp["dtype"] == np.int8:
                    tensor = np.clip(tensor, -128, 127)
                else:
                    tensor = np.clip(tensor, 0, 255)
                tensor = tensor.astype(inp["dtype"])
            else:
                tensor = tensor.astype(inp["dtype"])

            self.tflite_interpreter.set_tensor(inp["index"], tensor)
            self.tflite_interpreter.invoke()
            pred = self.tflite_interpreter.get_tensor(out["index"])
            out_val = pred.astype(np.float32).flatten()[0]
            out_scale, out_zero = out.get("quantization", (0.0, 0))
            if out["dtype"] in (np.int8, np.uint8) and out_scale not in (0.0, None):
                out_val = (out_val - float(out_zero)) * float(out_scale)
            conf = float(out_val)
        elif self.keras_model is not None:
            pred = self.keras_model.predict(arr.reshape(1, -1, 1), verbose=0)
            conf = float(np.asarray(pred).flatten()[0])

        if conf is None:
            # Hardware-like fallback based on instantaneous signal irregularity.
            roughness = float(np.mean(np.abs(np.diff(arr))))
            conf = max(0.01, min(0.99, fallback_bias + min(0.7, roughness * 8.0)))

        conf = max(0.0, min(1.0, conf))

        return {
            "anomaly": bool(conf >= self.threshold),
            "confidence": conf,
            "threshold": self.threshold,
        }


class DemoHardwareSimulator:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.base_url = args.base_url.rstrip("/")
        self.device_id = args.device_id
        self.queue_file = args.queue_file
        self.online = True
        self.stop_event = threading.Event()
        self.patient_id_db = None
        self.queue_lock = threading.Lock()
        self.sent_count = 0
        self.edge_count = 0
        self.last_calibration_at = 0.0

        model_path = args.edge_model
        if not model_path:
            model_path = os.path.join("final_models", "tiny_esp32", "tiny_transformer_esp32_final_int8.tflite")
        self.edge = EdgeTinyInference(model_path=model_path, threshold=args.edge_threshold)

        os.makedirs(os.path.dirname(self.queue_file), exist_ok=True)
        if not os.path.exists(self.queue_file):
            open(self.queue_file, "a", encoding="utf-8").close()

        self.pattern = self._parse_pattern(args.pattern)

    def _log(self, msg: str) -> None:
        logger = getattr(self.args, "logger", None)
        if callable(logger):
            try:
                logger(str(msg))
                return
            except Exception:
                pass
        print(msg)

    def _emit_window(self, window_info: Dict[str, object]) -> None:
        callback = getattr(self.args, "on_window", None)
        if callable(callback):
            try:
                callback(window_info)
            except Exception:
                pass

    def _parse_pattern(self, pattern: str) -> List[Tuple[Segment, int]]:
        preset = {
            "normal": Segment("normal", bpm=74.0, anomaly_bias=0.03),
            "tachy": Segment("tachy", bpm=122.0, anomaly_bias=0.72),
            "brady": Segment("brady", bpm=52.0, anomaly_bias=0.58),
            "irregular": Segment("irregular", bpm=88.0, anomaly_bias=0.66),
            "stress": Segment("stress", bpm=104.0, anomaly_bias=0.44),
        }
        output = []
        for token in pattern.split(","):
            token = token.strip()
            if not token:
                continue
            name, seconds = token.split(":", 1)
            name = name.strip().lower()
            sec = max(5, int(seconds.strip()))
            seg = preset.get(name)
            if seg is None:
                raise ValueError(f"Unknown pattern segment: {name}")
            output.append((seg, sec))
        if not output:
            output = [(preset["normal"], 30), (preset["irregular"], 20)]
        return output

    def _api(self, method: str, path: str, **kwargs):
        return requests.request(method, f"{self.base_url}{path}", timeout=self.args.timeout, **kwargs)

    def ensure_patient(self) -> None:
        r = self._api("GET", "/patients")
        r.raise_for_status()
        patients = r.json()
        existing = next((p for p in patients if p.get("patient_id") == self.args.patient_code), None)
        if existing:
            self.patient_id_db = int(existing["id"])
            return

        payload = {
            "patient_id": self.args.patient_code,
            "name": self.args.name,
            "age": self.args.age,
            "gender": self.args.gender,
            "email": self.args.email,
            "phone": self.args.phone,
        }
        c = self._api("POST", "/patients", json=payload)
        c.raise_for_status()
        self.patient_id_db = int(c.json()["id"])

    def _gen_waveform(self, bpm: float, anomaly: str) -> Tuple[List[float], List[float]]:
        # Use real ECG data from training set if available
        if USE_REAL_DATA:
            if anomaly == "normal":
                # Sample from normal set
                idx = np.random.choice(NORMAL_INDICES)
            else:
                # Any other pattern (tachy, brady, irregular, stress) - sample from anomaly set
                idx = np.random.choice(ANOMALY_INDICES)
            
            ecg_real = TRAINING_X[idx].astype(np.float32).tolist()
            # Generate physiologic PPG window length that matches estimator requirements.
            ppg_synth = self._synth_ppg_for_bpm(bpm, anomaly).tolist()
            return ecg_real, ppg_synth
        
        # Fallback to synthetic if real data not available
        fs = self.args.ecg_fs
        pfs = self.args.ppg_fs
        n = max(150, int(self.args.window_seconds * fs))
        pn = max(80, int(self.args.window_seconds * pfs))

        f_hz = max(0.6, min(3.0, bpm / 60.0))
        t = np.arange(n, dtype=np.float32) / float(fs)
        p = np.arange(pn, dtype=np.float32) / float(pfs)

        # ECG base morphology with harmonics and subtle drift.
        ecg = (
            0.06 * np.sin(2 * np.pi * f_hz * t)
            + 0.018 * np.sin(2 * np.pi * (2.2 * f_hz) * t)
            + 0.010 * np.sin(2 * np.pi * 0.25 * t)
        )

        # Inject rhythm irregularity for anomaly-like segments.
        if anomaly in ("irregular", "tachy", "brady"):
            jitter = 0.009 * np.sin(2 * np.pi * 0.85 * t + random.uniform(0.0, 3.1))
            ecg = ecg + jitter
            spike_count = max(2, int(0.02 * n))
            idx = np.random.choice(np.arange(20, n - 20), size=spike_count, replace=False)
            ecg[idx] += np.random.uniform(-0.06, 0.09, size=spike_count)

        ecg += np.random.normal(0.0, 0.008, size=n)

        ppg = (
            0.52
            + 0.09 * np.sin(2 * np.pi * f_hz * p + 0.4)
            + 0.02 * np.sin(2 * np.pi * (2.0 * f_hz) * p)
            + np.random.normal(0.0, 0.008, size=pn)
        )

        return ecg.astype(np.float32).tolist(), ppg.astype(np.float32).tolist()

    def _synth_ppg_for_bpm(self, bpm: float, anomaly: str) -> np.ndarray:
        """Generate PPG with realistic periodic content for robust BPM estimation."""
        pfs = self.args.ppg_fs
        pn = max(int(self.args.window_seconds * pfs), int(2.2 * pfs), 280)
        p = np.arange(pn, dtype=np.float32) / float(pfs)

        base_hz = max(0.67, min(3.0, float(bpm) / 60.0))
        amp = 0.09
        if anomaly in ("irregular", "stress"):
            amp = 0.10

        phase_mod = 0.08 * np.sin(2 * np.pi * 0.12 * p)
        ppg = (
            0.52
            + amp * np.sin(2 * np.pi * base_hz * p + phase_mod)
            + 0.028 * np.sin(2 * np.pi * (2.0 * base_hz) * p + 0.3)
            + 0.010 * np.sin(2 * np.pi * 0.18 * p)
        )

        if anomaly in ("irregular", "stress"):
            jitter = 0.02 * np.sin(2 * np.pi * 0.9 * p + random.uniform(0.0, 3.1))
            ppg = ppg + jitter

        ppg = ppg + np.random.normal(0.0, 0.006, size=pn)
        return ppg.astype(np.float32)

    def _gen_window_aligned_with_segment(self, segment: Segment) -> Tuple[List[float], List[float], Dict[str, float]]:
        """Sample a window whose edge score matches the segment intent.

        High-alert segments should usually cross threshold; normal segments should usually stay below.
        """
        is_alert_segment = segment.name in ("tachy", "brady", "irregular")
        best = None
        # For alert segments maximize confidence; for normal segments minimize confidence.
        best_score = -1.0 if is_alert_segment else 10.0

        # Try multiple draws from the dataset/synth generator so demo intent matches displayed behavior.
        for _ in range(60):
            ecg, ppg = self._gen_waveform(segment.bpm, segment.name)
            edge = self.edge.predict(ecg, fallback_bias=segment.anomaly_bias)

            conf = float(edge["confidence"])
            # Keep best candidate in case all attempts miss.
            if is_alert_segment:
                if conf > best_score:
                    best = (ecg, ppg, edge)
                    best_score = conf
            else:
                if conf < best_score:
                    best = (ecg, ppg, edge)
                    best_score = conf

            if is_alert_segment and edge["anomaly"]:
                return ecg, ppg, edge
            if (not is_alert_segment) and (not edge["anomaly"]):
                return ecg, ppg, edge

        # Fallback: return the closest sample and mark in logs so mismatch is explicit.
        self._log(
            f"[sim] segment_align_warn seg={segment.name} could not force intent after retries; "
            f"using conf={best[2]['confidence']:.3f} thr={best[2]['threshold']:.2f}"
        )
        return best

    def _queue_payload(self, payload: Dict[str, object]) -> None:
        with self.queue_lock:
            with open(self.queue_file, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload) + "\n")

    def _drain_queue(self) -> int:
        with self.queue_lock:
            if not os.path.exists(self.queue_file):
                return 0
            with open(self.queue_file, "r", encoding="utf-8") as handle:
                lines = [ln.strip() for ln in handle if ln.strip()]
            if not lines:
                return 0

            pending = [json.loads(ln) for ln in lines]
            unsent = []
            sent = 0
            for item in pending:
                try:
                    r = self._api("POST", "/readings", json=item)
                    if r.status_code == 201:
                        sent += 1
                        continue
                except Exception:
                    pass
                unsent.append(item)

            with open(self.queue_file, "w", encoding="utf-8") as handle:
                for item in unsent:
                    handle.write(json.dumps(item) + "\n")
            return sent

    def _sync_payload(self, payload: Dict[str, object]) -> bool:
        # Optional random network drop simulation.
        if self.args.cloud_drop_rate > 0 and random.random() < self.args.cloud_drop_rate:
            self._queue_payload(payload)
            self.online = False
            return False, None

        try:
            r = self._api("POST", "/readings", json=payload)
            if r.status_code == 201:
                self.online = True
                self.sent_count += 1
                body = r.json() if r.content else {}
                return True, body.get("prediction")
        except Exception:
            pass

        self.online = False
        self._queue_payload(payload)
        return False, None

    def _maybe_online_calibration(self) -> None:
        if not self.args.enable_online_calibration:
            return
        now = time.time()
        if now - self.last_calibration_at < self.args.calibration_every_sec:
            return
        self.last_calibration_at = now
        try:
            payload = {
                "window_size": self.args.calibration_window,
                "target_anomaly_rate": self.args.target_anomaly_rate,
                "min_threshold": self.args.calibration_min_threshold,
                "max_threshold": self.args.calibration_max_threshold,
            }
            r = self._api("POST", "/models/online-calibration", json=payload)
            if r.status_code == 200:
                body = r.json()
                self._log(
                    f"[cloud-calibration] status={body.get('status')} "
                    f"thr={body.get('threshold_new')} samples={body.get('samples')}"
                )
        except Exception as exc:
            self._log(f"[cloud-calibration] skipped: {exc}")

    def _sync_worker(self) -> None:
        while not self.stop_event.is_set():
            try:
                sent = self._drain_queue()
                if sent > 0:
                    self.online = True
                    self.sent_count += sent
                    self._log(f"[sync] flushed queued payloads: {sent}")
            except Exception as exc:
                self._log(f"[sync] error: {exc}")
            time.sleep(self.args.flush_interval_sec)

    def run(self) -> None:
        self.ensure_patient()
        self._log(f"[sim] patient db id={self.patient_id_db} code={self.args.patient_code}")
        self._log(f"[sim] data_source={'real_dataset' if USE_REAL_DATA else 'synthetic_fallback'}")
        self._log(
            f"[sim] edge_model_mode={self.edge.mode} "
            f"requested={self.edge.requested_model_path} resolved={self.edge.model_path}"
        )

        worker = threading.Thread(target=self._sync_worker, daemon=True)
        worker.start()

        cycle = 0
        try:
            while not self.stop_event.is_set():
                cycle += 1
                self._log(f"[sim] cycle {cycle} start")
                for segment, seconds in self.pattern:
                    if self.stop_event.is_set():
                        break
                    windows = max(1, int(seconds / self.args.window_seconds))
                    for _ in range(windows):
                        if self.stop_event.is_set():
                            break
                        ecg, ppg, edge = self._gen_window_aligned_with_segment(segment)
                        self.edge_count += 1

                        payload = {
                            "patient_id": self.args.patient_code,
                            "ecg_data": ecg,
                            "sampling_rate": self.args.ecg_fs,
                            "inference_model": self.args.cloud_model,
                            "inference_threshold": self.args.cloud_threshold,
                            "ppg_data": ppg,
                            "ppg_sampling_rate": self.args.ppg_fs,
                            "ppg_source": "device",
                            "device_id": self.device_id,
                            "location": self.args.location,
                            "notes": self.args.notes,
                        }

                        synced, cloud_pred = self._sync_payload(payload)
                        status = "cloud_delivered" if synced else "cloud_queued"
                        cloud_extra = ""
                        if isinstance(cloud_pred, dict):
                            c_anom = int(bool(cloud_pred.get("anomaly", False)))
                            c_conf = float(cloud_pred.get("confidence", 0.0) or 0.0)
                            c_thr = float(cloud_pred.get("threshold", self.args.cloud_threshold))
                            cloud_extra = f" cloud_pred={c_anom}@{c_conf:.3f}(thr={c_thr:.2f})"
                        self._log(
                            f"[edge] seg={segment.name:<9} bpm={segment.bpm:>6.1f} "
                            f"anom={int(edge['anomaly'])} conf={edge['confidence']:.3f} "
                            f"cloud={self.args.cloud_model}@{self.args.cloud_threshold:.2f} -> {status}{cloud_extra}"
                        )

                        self._emit_window(
                            {
                                "segment": segment.name,
                                "bpm": segment.bpm,
                                "ecg": ecg,
                                "ppg": ppg,
                                "edge": edge,
                                "cloud_pred": cloud_pred,
                                "synced": synced,
                            }
                        )

                        self._maybe_online_calibration()
                        for _ in range(int(self.args.window_seconds * 10)):
                            if self.stop_event.is_set():
                                break
                            time.sleep(0.1)

                if self.stop_event.is_set():
                    break
                if not self.args.loop:
                    break

        except KeyboardInterrupt:
            self._log("[sim] stopped by user")
        finally:
            self.stop_event.set()
            worker.join(timeout=2.0)
            queued = 0
            if os.path.exists(self.queue_file):
                with open(self.queue_file, "r", encoding="utf-8") as handle:
                    queued = sum(1 for ln in handle if ln.strip())
            self._log(
                f"[sim] done edge_windows={self.edge_count} cloud_sent={self.sent_count} queued={queued}"
            )

    def request_stop(self) -> None:
        """Signal simulator to stop gracefully."""
        self.stop_event.set()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-time hardware-path simulator for demos")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--timeout", type=float, default=20.0)

    p.add_argument("--patient-code", default="IN013")
    p.add_argument("--name", default="Demo Stream Patient")
    p.add_argument("--age", type=int, default=42)
    p.add_argument("--gender", default="Male")
    p.add_argument("--email", default="demo.patient@example.com")
    p.add_argument("--phone", default="9999999999")

    p.add_argument("--device-id", default="ESP32-DEMO-01")
    p.add_argument("--location", default="Home")
    p.add_argument("--notes", default="")

    p.add_argument("--edge-model", default=None, help="Path to tiny edge model (.tflite/.keras/.h5)")
    p.add_argument("--edge-threshold", type=float, default=0.9)
    p.add_argument("--cloud-model", default="tiny_esp32", choices=["tiny_esp32", "main"], help="Backend inference model key")
    p.add_argument("--cloud-threshold", type=float, default=0.89, help="Backend inference threshold for selected model")

    p.add_argument("--window-seconds", type=int, default=5)
    p.add_argument("--ecg-fs", type=int, default=250)
    p.add_argument("--ppg-fs", type=int, default=125)
    p.add_argument("--pattern", default="normal:30,tachy:20,irregular:20,brady:20")
    p.add_argument("--loop", action="store_true")

    p.add_argument("--cloud-drop-rate", type=float, default=0.0, help="Simulated random cloud outage probability [0..1]")
    p.add_argument("--queue-file", default=DEFAULT_QUEUE_FILE)
    p.add_argument("--flush-interval-sec", type=int, default=5)

    p.add_argument("--enable-online-calibration", action="store_true")
    p.add_argument("--calibration-every-sec", type=int, default=30)
    p.add_argument("--calibration-window", type=int, default=250)
    p.add_argument("--target-anomaly-rate", type=float, default=0.12)
    p.add_argument("--calibration-min-threshold", type=float, default=0.20)
    p.add_argument("--calibration-max-threshold", type=float, default=0.90)
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    sim = DemoHardwareSimulator(args)
    sim.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
