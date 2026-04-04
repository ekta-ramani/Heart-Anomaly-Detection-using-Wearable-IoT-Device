"""Desktop GUI wrapper for demo hardware simulator.

Build (one-file exe):
  pyinstaller --onefile --windowed demo_simulator_app.py -n "ECG Demo Simulator"
"""

import threading
import tkinter as tk
from tkinter import ttk, messagebox
import argparse
import requests
from datetime import datetime
import time
import sys
from pathlib import Path

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from demo_hardware_simulator import DemoHardwareSimulator


APP_BUILD_TAG = "demo-gui-2026-03-31-01"
RECOMMENDED_CLOUD_THRESHOLDS = {
    "tiny_esp32": 0.89,
    "main": 0.50,
}


class DemoSimulatorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ECG Demo Simulator")
        self.geometry("1120x860")
        self.resizable(True, True)

        self.simulator = None
        self.sim_thread = None
        self.advanced_visible = False
        self.readings_counter_job = None
        self.patient_db_id = None
        self.last_count = None
        self.latest_window = None
        self._next_patient_resolve_at = 0.0

        self._build_ui()
        self._log_runtime_fingerprint()

    def _build_ui(self):
        pad = {"padx": 8, "pady": 6}
        frame = ttk.Frame(self)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        title = ttk.Label(frame, text="Realistic Hardware Demo Simulator", font=("Segoe UI", 14, "bold"))
        title.grid(row=0, column=0, columnspan=4, sticky="w", **pad)

        subtitle = ttk.Label(
            frame,
            text="Quick Demo mode streams immediately to the same backend path used by hardware.",
            foreground="#444",
        )
        subtitle.grid(row=1, column=0, columnspan=4, sticky="w", **pad)

        self.vars = {
            "base_url": tk.StringVar(value="http://127.0.0.1:5000/api"),
            "patient_code": tk.StringVar(value="IN013"),
            "name": tk.StringVar(value="Demo Patient"),
            "age": tk.StringVar(value="42"),
            "gender": tk.StringVar(value="Male"),
            "email": tk.StringVar(value="demo.patient@example.com"),
            "phone": tk.StringVar(value="9999999999"),
            "device_id": tk.StringVar(value="ESP32-DEMO-01"),
            "location": tk.StringVar(value="Home"),
            "notes": tk.StringVar(value=""),
            "pattern": tk.StringVar(value="normal:30,tachy:20,irregular:20,brady:20"),
            "window_seconds": tk.StringVar(value="5"),
            "edge_threshold": tk.StringVar(value="0.89"),
            "cloud_model": tk.StringVar(value="tiny_esp32"),
            "cloud_threshold": tk.StringVar(value="0.89"),
            "cloud_drop_rate": tk.StringVar(value="0.0"),
            "queue_file": tk.StringVar(value="demo_device_queue/pending_payloads.jsonl"),
            "edge_model": tk.StringVar(value="final_models/tiny_esp32/tiny_transformer_esp32_final.keras"),
            "loop": tk.BooleanVar(value=True),
            "enable_online_calibration": tk.BooleanVar(value=False),
            "target_anomaly_rate": tk.StringVar(value="0.12"),
        }

        self.quick_pattern = tk.StringVar(value="Balanced Demo")
        self.profile_presets = {
            "Balanced Demo": {
                "pattern": "normal:35,tachy:25,irregular:20,brady:20",
                "edge_thr": 0.60,
                "cloud_thr": 0.60,
            },
            "Mostly Normal": {
                "pattern": "normal:92,stress:5,irregular:3",
                "edge_thr": 0.80,
                "cloud_thr": 0.80,
            },
            "High Alert Demo": {
                "pattern": "tachy:35,irregular:35,brady:20,normal:10",
                "edge_thr": 0.45,
                "cloud_thr": 0.45,
            },
            "Brady Focus": {
                "pattern": "normal:20,brady:55,irregular:25",
                "edge_thr": 0.50,
                "cloud_thr": 0.50,
            },
        }

        quick_box = ttk.LabelFrame(frame, text="Quick Demo")
        quick_box.grid(row=2, column=0, columnspan=4, sticky="we", padx=8, pady=8)
        quick_box.grid_columnconfigure(1, weight=1)

        ttk.Label(quick_box, text="Backend URL").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(quick_box, textvariable=self.vars["base_url"], width=52).grid(row=0, column=1, columnspan=2, sticky="we", **pad)

        ttk.Label(quick_box, text="Patient Code").grid(row=1, column=0, sticky="w", **pad)
        ttk.Entry(quick_box, textvariable=self.vars["patient_code"], width=20).grid(row=1, column=1, sticky="w", **pad)

        ttk.Label(quick_box, text="Patient Name").grid(row=2, column=0, sticky="w", **pad)
        ttk.Entry(quick_box, textvariable=self.vars["name"], width=30).grid(row=2, column=1, sticky="w", **pad)

        ttk.Label(quick_box, text="Scenario").grid(row=3, column=0, sticky="w", **pad)
        ttk.Combobox(
            quick_box,
            textvariable=self.quick_pattern,
            values=list(self.profile_presets.keys()),
            state="readonly",
            width=28,
        ).grid(row=3, column=1, sticky="w", **pad)

        self.quick_start_btn = ttk.Button(quick_box, text="Start Quick Demo", command=self.start_quick_demo)
        self.quick_start_btn.grid(row=4, column=0, sticky="w", padx=8, pady=10)

        self.stop_btn = ttk.Button(quick_box, text="Stop", command=self.stop_simulation, state=tk.DISABLED)
        self.stop_btn.grid(row=4, column=1, sticky="w", padx=8, pady=10)

        self.refresh_count_btn = ttk.Button(quick_box, text="Refresh Count", command=self._manual_refresh_count)
        self.refresh_count_btn.grid(row=4, column=2, sticky="w", padx=8, pady=10)

        self.toggle_btn = ttk.Button(quick_box, text="Show Advanced", command=self._toggle_advanced)
        self.toggle_btn.grid(row=4, column=3, sticky="e", padx=8, pady=10)

        self.status_var = tk.StringVar(value="Idle")
        ttk.Label(frame, textvariable=self.status_var, font=("Segoe UI", 10, "bold")).grid(row=3, column=0, columnspan=4, sticky="w", **pad)

        self.visibility_var = tk.StringVar(value="Frontend visibility: not started")
        ttk.Label(frame, textvariable=self.visibility_var, foreground="#1f5f1f").grid(row=4, column=0, columnspan=4, sticky="w", **pad)

        self.hint_var = tk.StringVar(value="Tip: Open Admin Dashboard -> Patients and search patient code to see live growth.")
        ttk.Label(frame, textvariable=self.hint_var, wraplength=820, foreground="#555").grid(row=5, column=0, columnspan=4, sticky="w", **pad)

        log_box = ttk.LabelFrame(frame, text="Live Simulator Log")
        log_box.grid(row=6, column=0, columnspan=4, sticky="nsew", padx=8, pady=8)
        self.log_text = tk.Text(log_box, height=10, wrap=tk.WORD)
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.log_text.configure(state=tk.DISABLED)

        plot_box = ttk.LabelFrame(frame, text="Live ECG Plotter")
        plot_box.grid(row=7, column=0, columnspan=4, sticky="nsew", padx=8, pady=8)
        plot_box.grid_rowconfigure(0, weight=1)
        plot_box.grid_columnconfigure(0, weight=1)

        self.plot_status_var = tk.StringVar(value="Plot idle")
        ttk.Label(plot_box, textvariable=self.plot_status_var, foreground="#444").grid(row=0, column=0, sticky="w", padx=6, pady=(6, 0))

        self.plot_figure = Figure(figsize=(8, 2.8), dpi=100)
        self.plot_axis = self.plot_figure.add_subplot(111)
        self.plot_axis.set_title("Outgoing ECG window")
        self.plot_axis.set_xlabel("Sample")
        self.plot_axis.set_ylabel("Amplitude")
        self.plot_axis.grid(True, alpha=0.25)
        (self.plot_line,) = self.plot_axis.plot([], [], color="#c0392b", linewidth=1.2)
        self.plot_canvas = FigureCanvasTkAgg(self.plot_figure, master=plot_box)
        self.plot_canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew", padx=6, pady=6)

        self.advanced_frame = ttk.LabelFrame(frame, text="Advanced Settings")
        self.advanced_frame.grid(row=8, column=0, columnspan=4, sticky="we", padx=8, pady=8)

        rows = [
            ("Backend URL", "base_url"),
            ("Patient Code", "patient_code"),
            ("Patient Name", "name"),
            ("Age", "age"),
            ("Gender", "gender"),
            ("Email", "email"),
            ("Phone", "phone"),
            ("Device ID", "device_id"),
            ("Location", "location"),
            ("Notes", "notes"),
            ("Pattern", "pattern"),
            ("Window Seconds", "window_seconds"),
            ("Edge Threshold", "edge_threshold"),
            ("Cloud Model (Backend)", "cloud_model"),
            ("Cloud Threshold", "cloud_threshold"),
            ("Cloud Drop Rate", "cloud_drop_rate"),
            ("Queue File", "queue_file"),
            ("Edge Model Path", "edge_model"),
            ("Target Anomaly Rate", "target_anomaly_rate"),
        ]

        for idx, (label, key) in enumerate(rows, start=1):
            ttk.Label(self.advanced_frame, text=label).grid(row=idx, column=0, sticky="w", **pad)
            ttk.Entry(self.advanced_frame, textvariable=self.vars[key], width=66).grid(row=idx, column=1, columnspan=3, sticky="we", **pad)

        ttk.Checkbutton(self.advanced_frame, text="Loop Continuously", variable=self.vars["loop"]).grid(row=19, column=0, columnspan=2, sticky="w", **pad)
        ttk.Checkbutton(self.advanced_frame, text="Enable Online Calibration", variable=self.vars["enable_online_calibration"]).grid(row=19, column=2, columnspan=2, sticky="w", **pad)

        self.start_btn = ttk.Button(self.advanced_frame, text="Start Advanced", command=self.start_simulation)
        self.start_btn.grid(row=20, column=0, sticky="w", padx=8, pady=8)

        self.advanced_frame.grid_remove()

        for col in range(4):
            frame.grid_columnconfigure(col, weight=1)
        frame.grid_rowconfigure(6, weight=1)
        frame.grid_rowconfigure(7, weight=1)

        self._start_readings_counter()

    def _runtime_fingerprint(self):
        frozen = getattr(sys, "frozen", False)
        if frozen:
            mode = "EXE"
            location = Path(sys.executable).resolve()
        else:
            mode = "PY"
            location = Path(__file__).resolve()
        return f"build={APP_BUILD_TAG} mode={mode} path={location}"

    def _log_runtime_fingerprint(self):
        self._append_log(self._runtime_fingerprint())

    def _append_log(self, message: str):
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {message}\n"
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, line)
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _threadsafe_log(self, message: str):
        """Schedule log writes on the Tk main thread."""
        try:
            self.after(0, lambda m=str(message): self._append_log(m))
        except Exception:
            pass

    def _threadsafe_window_update(self, window_info: dict):
        """Schedule live plot updates on the Tk main thread."""
        try:
            self.after(0, lambda info=dict(window_info): self._update_live_plot(info))
        except Exception:
            pass

    def _update_live_plot(self, window_info: dict):
        ecg = window_info.get("ecg") or []
        segment = window_info.get("segment", "")
        edge = window_info.get("edge") or {}
        cloud_pred = window_info.get("cloud_pred") or {}

        if not ecg:
            return

        # Plot exact ECG values that were sent to backend.
        y = list(ecg)
        x = list(range(len(y)))
        self.plot_line.set_data(x, y)
        self.plot_axis.relim()
        self.plot_axis.autoscale_view()
        self.plot_axis.set_title(
            f"Outgoing ECG window | seg={segment} | edge={int(bool(edge.get('anomaly')))}@{float(edge.get('confidence', 0.0)):.3f} | cloud={int(bool(cloud_pred.get('anomaly')))}@{float(cloud_pred.get('confidence', 0.0)):.3f}"
        )
        self.plot_canvas.draw_idle()
        self.plot_status_var.set(
            f"Plot updated: {segment} | samples={len(y)} | sent={'yes' if window_info.get('synced') else 'queued'}"
        )

    def _toggle_advanced(self):
        self.advanced_visible = not self.advanced_visible
        if self.advanced_visible:
            self.advanced_frame.grid()
            self.toggle_btn.configure(text="Hide Advanced")
        else:
            self.advanced_frame.grid_remove()
            self.toggle_btn.configure(text="Show Advanced")

    def start_quick_demo(self):
        selected = self.quick_pattern.get().strip()
        preset = self.profile_presets.get(selected, self.profile_presets["Balanced Demo"])
        self.vars["pattern"].set(preset["pattern"])
        self.vars["loop"].set(True)
        self.vars["cloud_drop_rate"].set("0.0")
        self.vars["window_seconds"].set("5")
        edge_thr = float(preset["edge_thr"])
        cloud_thr = float(preset["cloud_thr"])

        self.vars["edge_threshold"].set(f"{edge_thr:.2f}")
        self.vars["cloud_model"].set("tiny_esp32")
        self.vars["cloud_threshold"].set(f"{cloud_thr:.2f}")
        self._append_log(
            f"quick_profile={selected} pattern={preset['pattern']} thresholds edge={edge_thr:.2f} cloud={cloud_thr:.2f}"
        )
        self.start_simulation()

    def _build_args(self):
        try:
            age = int(self.vars["age"].get())
            window_seconds = int(self.vars["window_seconds"].get())
            edge_threshold = float(self.vars["edge_threshold"].get())
            cloud_threshold = float(self.vars["cloud_threshold"].get())
            cloud_drop_rate = float(self.vars["cloud_drop_rate"].get())
            target_anomaly_rate = float(self.vars["target_anomaly_rate"].get())
        except ValueError as exc:
            raise ValueError(f"Invalid numeric input: {exc}")

        return argparse.Namespace(
            base_url=self.vars["base_url"].get().strip(),
            timeout=20.0,
            patient_code=self.vars["patient_code"].get().strip(),
            name=self.vars["name"].get().strip(),
            age=age,
            gender=self.vars["gender"].get().strip(),
            email=self.vars["email"].get().strip(),
            phone=self.vars["phone"].get().strip(),
            device_id=self.vars["device_id"].get().strip(),
            location=self.vars["location"].get().strip(),
            notes=self.vars["notes"].get().strip(),
            edge_model=self.vars["edge_model"].get().strip() or None,
            edge_threshold=edge_threshold,
            cloud_model=self.vars["cloud_model"].get().strip() or "tiny_esp32",
            cloud_threshold=cloud_threshold,
            window_seconds=window_seconds,
            ecg_fs=250,
            ppg_fs=125,
            pattern=self.vars["pattern"].get().strip(),
            loop=bool(self.vars["loop"].get()),
            cloud_drop_rate=cloud_drop_rate,
            queue_file=self.vars["queue_file"].get().strip(),
            flush_interval_sec=5,
            enable_online_calibration=bool(self.vars["enable_online_calibration"].get()),
            calibration_every_sec=30,
            calibration_window=250,
            target_anomaly_rate=target_anomaly_rate,
            calibration_min_threshold=0.20,
            calibration_max_threshold=0.90,
        )

    def _auto_fix_cloud_threshold(self):
        """Guard against accidental threshold/model mismatch in the UI."""
        model_key = self.vars["cloud_model"].get().strip().lower() or "tiny_esp32"
        recommended = RECOMMENDED_CLOUD_THRESHOLDS.get(model_key)
        if recommended is None:
            return

        raw = self.vars["cloud_threshold"].get().strip()
        try:
            current = float(raw)
        except ValueError:
            self.vars["cloud_threshold"].set(f"{recommended:.2f}")
            self._append_log(
                f"cloud threshold auto-set for model={model_key}: {recommended:.2f}"
            )
            return

        # Common pitfall: switch cloud model to 'main' but keep tiny threshold 0.89.
        if model_key == "main" and abs(current - 0.89) < 1e-9:
            self.vars["cloud_threshold"].set(f"{recommended:.2f}")
            self._append_log(
                f"cloud threshold adjusted for model=main: 0.89 -> {recommended:.2f}"
            )

    def start_simulation(self):
        if self.sim_thread and self.sim_thread.is_alive():
            return

        try:
            self._auto_fix_cloud_threshold()
            args = self._build_args()
            health = requests.get(args.base_url.rstrip("/") + "/health", timeout=8)
            if health.status_code != 200:
                raise RuntimeError(f"Backend health check failed: HTTP {health.status_code}")
            self._append_log(f"health OK: model={health.json().get('current_model')}")
            args.logger = self._threadsafe_log
            args.on_window = self._threadsafe_window_update
            self.simulator = DemoHardwareSimulator(args)
        except Exception as exc:
            messagebox.showerror("Invalid Config", str(exc))
            return

        self.status_var.set("Running...")
        self.start_btn.configure(state=tk.DISABLED)
        self.quick_start_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)

        self.patient_db_id = None
        self.last_count = None
        self._next_patient_resolve_at = 0.0
        self.visibility_var.set("Frontend visibility: resolving patient and counting readings...")
        self._append_log(
            f"start: patient_code={args.patient_code} cloud_model={args.cloud_model} threshold={args.cloud_threshold} drop={args.cloud_drop_rate}"
        )

        def runner():
            try:
                self.simulator.run()
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Simulation Error", str(exc)))
            finally:
                self.after(0, self._on_simulation_stopped)

        self.sim_thread = threading.Thread(target=runner, daemon=True)
        self.sim_thread.start()
        self._start_readings_counter()

    def _start_readings_counter(self):
        self._stop_readings_counter()
        self.readings_counter_job = self.after(1200, self._poll_readings_count)

    def _manual_refresh_count(self):
        self._poll_readings_count()

    def _stop_readings_counter(self):
        if self.readings_counter_job is not None:
            try:
                self.after_cancel(self.readings_counter_job)
            except Exception:
                pass
            self.readings_counter_job = None

    def _poll_readings_count(self):
        base = self.vars["base_url"].get().strip().rstrip("/")
        code = self.vars["patient_code"].get().strip()
        now = time.time()
        try:
            if self.patient_db_id is None or now >= self._next_patient_resolve_at:
                rp = requests.get(base + "/patients", timeout=8)
                self._next_patient_resolve_at = now + 20.0
                if rp.status_code == 200:
                    patient = next((p for p in rp.json() if p.get("patient_id") == code), None)
                    if patient is not None:
                        resolved_id = int(patient["id"])
                        if self.patient_db_id != resolved_id:
                            self.patient_db_id = resolved_id
                            self.last_count = None

            if self.patient_db_id is not None:
                rr = requests.get(base + f"/patients/{self.patient_db_id}/readings/count", timeout=8)
                if rr.status_code == 200:
                    payload = rr.json() or {}
                    cnt = int(payload.get("count", 0))
                    delta = ""
                    if self.last_count is not None:
                        change = cnt - self.last_count
                        if change > 0:
                            delta = f" (+{change})"
                    self.last_count = cnt
                    self.visibility_var.set(
                        f"Frontend visibility: patient {code} now has {cnt} readings{delta} in backend (Admin/Patient app should show these)."
                    )
                elif rr.status_code == 404:
                    self.patient_db_id = None
                    self.last_count = None
                    self.visibility_var.set("Frontend visibility: patient mapping stale, re-resolving...")
                else:
                    self.visibility_var.set(f"Frontend visibility: readings API returned {rr.status_code}")
            else:
                self.visibility_var.set("Frontend visibility: patient code not found yet (will auto-create on first run).")
        except Exception as exc:
            self.visibility_var.set(f"Frontend visibility: waiting for backend ({exc})")
        self.readings_counter_job = self.after(2500, self._poll_readings_count)

    def stop_simulation(self):
        if self.simulator is not None:
            self.simulator.request_stop()
            self.status_var.set("Stopping...")

    def _on_simulation_stopped(self):
        self.status_var.set("Stopped")
        self.start_btn.configure(state=tk.NORMAL)
        self.quick_start_btn.configure(state=tk.NORMAL)
        self.stop_btn.configure(state=tk.DISABLED)
        if self.simulator is not None:
            self._append_log(
                f"stopped: edge_windows={self.simulator.edge_count} cloud_sent={self.simulator.sent_count}"
            )


def main():
    app = DemoSimulatorApp()
    app.mainloop()


if __name__ == "__main__":
    main()
