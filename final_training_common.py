import os
import subprocess
import sys
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


def run_python(script_path: str, args: list) -> None:
    cmd = [sys.executable, script_path] + args
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def load_edge_metrics(csv_path: str, model_name: str = "tiny_transformer") -> Dict[str, float]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Expected metrics CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    row = df[df["model"] == model_name]
    if row.empty:
        raise ValueError(f"Model '{model_name}' not found in {csv_path}")

    rec = row.iloc[0].to_dict()
    return {
        "accuracy": float(rec["accuracy"]),
        "precision": float(rec["precision"]),
        "recall": float(rec["recall"]),
        "f1": float(rec["f1"]),
        "fp": int(rec["fp"]),
        "fn": int(rec["fn"]),
        "tp": int(rec["tp"]),
        "tn": int(rec["tn"]),
        "best_threshold": float(rec["best_threshold"]),
        "tflite_int8_size_kb": float(rec["tflite_int8_size_kb"]),
        "tflite_size_kb": float(rec["tflite_size_kb"]),
        "keras_size_kb": float(rec["keras_size_kb"]),
    }


def check_edge_target(
    metrics: Dict[str, float],
    baseline: Dict[str, float],
    size_tol_kb: float = 0.3,
    acc_tol: float = 1e-4,
) -> Tuple[bool, str]:
    checks = [
        (
            metrics["accuracy"] + acc_tol >= baseline["accuracy"],
            f"accuracy {metrics['accuracy']:.4f} >= {baseline['accuracy']:.4f} (tol {acc_tol})",
        ),
        (metrics["fn"] <= baseline["fn"], f"fn {metrics['fn']} <= {baseline['fn']}"),
        (metrics["fp"] <= baseline["fp"], f"fp {metrics['fp']} <= {baseline['fp']}"),
        (
            abs(metrics["tflite_int8_size_kb"] - baseline["tflite_int8_size_kb"]) <= size_tol_kb,
            f"int8 size {metrics['tflite_int8_size_kb']:.2f} ~= {baseline['tflite_int8_size_kb']:.2f} (+/-{size_tol_kb:.2f})",
        ),
    ]
    ok = all(c[0] for c in checks)
    msg = " | ".join([f"{'PASS' if c[0] else 'FAIL'}: {c[1]}" for c in checks])
    return ok, msg


def evaluate_main_model(model_path: str, seed: int = 42, test_size: float = 0.15, val_size: float = 0.15) -> Dict[str, float]:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    X = np.load("X.npy")
    y_path = "y.npy" if os.path.exists("y.npy") else "Y.npy"
    y = np.load(y_path)

    X = (X - np.mean(X, axis=1, keepdims=True)) / (np.std(X, axis=1, keepdims=True) + 1e-6)
    X = X[..., np.newaxis]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    rel_val = val_size / (1.0 - test_size)
    _, X_val, _, y_val = train_test_split(
        X_temp, y_temp, test_size=rel_val, random_state=seed, stratify=y_temp
    )

    model = tf.keras.models.load_model(model_path, compile=False)

    y_val_prob = model.predict(X_val, verbose=0).ravel()
    best_threshold = 0.5
    best_key = None
    for t in np.linspace(0.1, 0.9, 81):
        y_val_pred = (y_val_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, y_val_pred, labels=[0, 1]).ravel()
        f1 = f1_score(y_val, y_val_pred, zero_division=0)
        key = (fp + fn, fn, -f1)
        if best_key is None or key < best_key:
            best_key = key
            best_threshold = float(t)

    y_test_prob = model.predict(X_test, verbose=0).ravel()
    y_test_pred = (y_test_prob >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred, labels=[0, 1]).ravel()

    return {
        "accuracy": float(accuracy_score(y_test, y_test_pred)),
        "precision": float(precision_score(y_test, y_test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_test_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_test_pred, zero_division=0)),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "tn": int(tn),
        "best_threshold": float(best_threshold),
    }


def check_main_target(metrics: Dict[str, float], baseline: Dict[str, float], acc_tol: float = 1e-4) -> Tuple[bool, str]:
    checks = [
        (
            metrics["accuracy"] + acc_tol >= baseline["accuracy"],
            f"accuracy {metrics['accuracy']:.4f} >= {baseline['accuracy']:.4f} (tol {acc_tol})",
        ),
        (metrics["fn"] <= baseline["fn"], f"fn {metrics['fn']} <= {baseline['fn']}"),
        (metrics["fp"] <= baseline["fp"], f"fp {metrics['fp']} <= {baseline['fp']}"),
    ]
    ok = all(c[0] for c in checks)
    msg = " | ".join([f"{'PASS' if c[0] else 'FAIL'}: {c[1]}" for c in checks])
    return ok, msg
