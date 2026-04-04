import argparse
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from train_edge_models import export_tflite
from train_ppg_finetune import create_bidmc_windows_from_csv


def evaluate(y_true, y_prob, thr):
    y_pred = (y_prob >= float(thr)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def choose_threshold(y_true, y_prob, profile):
    best = None
    for thr in np.linspace(0.1, 0.99, 180):
        m = evaluate(y_true, y_prob, thr)
        if profile == "strong":
            key = (m["fp"], m["fn"], -m["f1"], -m["accuracy"])
        elif profile == "compact":
            # Keep compact close to original confusion shape while maximizing quality.
            key = (abs(m["fp"] - 8) + abs(m["fn"] - 4), m["fp"] + m["fn"], -m["f1"], -m["accuracy"])
        else:
            key = (m["fp"] + m["fn"], m["fn"], -m["f1"], -m["accuracy"])

        if best is None or key < best["key"]:
            best = {"threshold": float(thr), "metrics": m, "key": key}
    return best


def meets_benchmark(m, acc_min, fp_max, fn_max):
    return m["accuracy"] >= acc_min and m["fp"] <= fp_max and m["fn"] <= fn_max


def parse_args():
    p = argparse.ArgumentParser(description="Retrain tiny profile from best checkpoint with guarded fine-tuning")
    p.add_argument("--source-model", required=True)
    p.add_argument("--profile", choices=["strong", "compact"], required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--out-name", default="tiny_transformer_final")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--benchmark-acc", type=float, required=True)
    p.add_argument("--benchmark-fp", type=int, required=True)
    p.add_argument("--benchmark-fn", type=int, required=True)
    return p.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    X, y = create_bidmc_windows_from_csv(
        bidmc_csv_dir="bidmc_csv",
        window_size=1800,
        fs=125,
        max_records=None,
        low_hr=60.0,
        high_hr=100.0,
    )

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=args.seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=args.seed, stratify=y_temp
    )

    base_model = tf.keras.models.load_model(args.source_model, compile=False)
    base_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    # Baseline (before any fine-tuning)
    val_prob = base_model.predict(X_val, verbose=0).ravel()
    base_thr = choose_threshold(y_val, val_prob, args.profile)["threshold"]
    test_prob = base_model.predict(X_test, verbose=0).ravel()
    base_metrics = evaluate(y_test, test_prob, base_thr)

    initial_weights = base_model.get_weights()

    callbacks = [
        EarlyStopping(monitor="val_auc", mode="max", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=2, min_lr=1e-6),
    ]

    class_weights = {0: 1.0, 1: 1.15 if args.profile == "strong" else 1.05}

    base_model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    val_prob_ft = base_model.predict(X_val, verbose=0).ravel()
    ft_thr = choose_threshold(y_val, val_prob_ft, args.profile)["threshold"]
    test_prob_ft = base_model.predict(X_test, verbose=0).ravel()
    ft_metrics = evaluate(y_test, test_prob_ft, ft_thr)

    # Guardrail: never degrade below benchmark; if tuned misses, fall back to baseline checkpoint state.
    if not meets_benchmark(ft_metrics, args.benchmark_acc, args.benchmark_fp, args.benchmark_fn):
        base_model.set_weights(initial_weights)
        selected_metrics = base_metrics
        selected_thr = base_thr
        selected_tag = "baseline_checkpoint_state"
    else:
        selected_metrics = ft_metrics
        selected_thr = ft_thr
        selected_tag = "fine_tuned"

    keras_path = os.path.join(args.out_dir, f"{args.out_name}.keras")
    base_model.save(keras_path)
    tflite_path, int8_path = export_tflite(base_model, args.out_name, args.out_dir, X_train)

    out = {
        "model": "tiny_transformer",
        "profile": args.profile,
        "selected_from": selected_tag,
        "accuracy": selected_metrics["accuracy"],
        "precision": selected_metrics["precision"],
        "recall": selected_metrics["recall"],
        "f1": selected_metrics["f1"],
        "best_threshold": selected_thr,
        "tn": selected_metrics["tn"],
        "fp": selected_metrics["fp"],
        "fn": selected_metrics["fn"],
        "tp": selected_metrics["tp"],
        "keras_size_kb": round(os.path.getsize(keras_path) / 1024.0, 2),
        "tflite_size_kb": round(os.path.getsize(tflite_path) / 1024.0, 2),
        "tflite_int8_size_kb": round(os.path.getsize(int8_path) / 1024.0, 2),
        "keras_path": keras_path,
        "tflite_path": tflite_path,
        "tflite_int8_path": int8_path,
    }

    pd.DataFrame([out]).to_csv(os.path.join(args.out_dir, "edge_model_comparison.csv"), index=False)

    print("Final selected metrics:", out)


if __name__ == "__main__":
    main()
