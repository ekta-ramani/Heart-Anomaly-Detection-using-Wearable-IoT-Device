import argparse
import os
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from tensorflow.keras import Model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Conv1D, Dense, Dropout, GlobalAveragePooling1D, Input, LayerNormalization, MaxPooling1D, MultiHeadAttention

from train_ppg_finetune import create_bidmc_windows_from_csv


def parse_args():
    parser = argparse.ArgumentParser(description="Train and compare edge-friendly CNN and Tiny Transformer models.")
    parser.add_argument("--bidmc-csv-dir", default="bidmc_csv", help="Path containing BIDMC CSV files")
    parser.add_argument("--window-size", type=int, default=1800, help="Window length")
    parser.add_argument("--fs", type=int, default=125, help="Sampling rate")
    parser.add_argument("--low-hr", type=float, default=60.0, help="Low heart-rate threshold")
    parser.add_argument("--high-hr", type=float, default=100.0, help="High heart-rate threshold")
    parser.add_argument("--epochs", type=int, default=40, help="Max epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out-dir", default="edge_outputs", help="Directory to store trained models and reports")
    parser.add_argument("--models", default="tiny_cnn,tiny_transformer", help="Comma-separated models to train")
    parser.add_argument(
        "--transformer-profile",
        default="strong",
        choices=["esp32_safe", "compact", "balanced", "strong"],
        help="Tiny transformer size/accuracy profile",
    )
    parser.add_argument("--disable-early-stopping", action="store_true", help="Train for full epochs without early stopping")
    return parser.parse_args()


def ensure_gpu_or_warn():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print("Detected GPUs:")
        for gpu in gpus:
            print("-", gpu)
    else:
        print("Warning: No GPU detected, training will run on CPU.")


def compute_class_weights(y):
    classes, counts = np.unique(y, return_counts=True)
    total = float(np.sum(counts))
    num_classes = float(len(classes))
    return {int(c): total / (num_classes * float(cnt)) for c, cnt in zip(classes, counts)}


def oversample_minority(X, y, seed=42):
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        return X, y

    c0, c1 = int(classes[0]), int(classes[1])
    n0, n1 = int(counts[0]), int(counts[1])
    if n0 == n1:
        return X, y

    rng = np.random.default_rng(seed)
    maj_class = c0 if n0 > n1 else c1
    min_class = c1 if maj_class == c0 else c0

    idx_maj = np.where(y == maj_class)[0]
    idx_min = np.where(y == min_class)[0]
    needed = len(idx_maj) - len(idx_min)
    if needed <= 0:
        return X, y

    add_idx = rng.choice(idx_min, size=needed, replace=True)
    new_idx = np.concatenate([np.arange(len(y)), add_idx])
    rng.shuffle(new_idx)
    return X[new_idx], y[new_idx]


def tiny_transformer_block(x, head_size=16, num_heads=2, ff_dim=32, dropout=0.1):
    attn = MultiHeadAttention(num_heads=num_heads, key_dim=head_size)(x, x)
    attn = Dropout(dropout)(attn)
    x = LayerNormalization()(x + attn)

    ff = Dense(ff_dim, activation="relu")(x)
    ff = Dropout(dropout)(ff)
    ff = Dense(x.shape[-1])(ff)

    return LayerNormalization()(x + ff)


def build_tiny_transformer(input_shape, learning_rate, profile="strong"):
    inputs = Input(shape=input_shape)

    if profile == "esp32_safe":
        c1, c2, blocks, ff_dim, dropout, dense_units, head_size, num_heads = 8, 10, 1, 16, 0.12, 12, 8, 1
    elif profile == "compact":
        c1, c2, blocks, ff_dim, dropout, dense_units, head_size, num_heads = 10, 14, 1, 24, 0.12, 18, 8, 1
    elif profile == "balanced":
        c1, c2, blocks, ff_dim, dropout, dense_units, head_size, num_heads = 12, 18, 2, 36, 0.14, 22, 12, 2
    else:
        c1, c2, blocks, ff_dim, dropout, dense_units, head_size, num_heads = 16, 24, 2, 48, 0.15, 28, 16, 2

    # Downsample long PPG sequences before attention to improve optimization stability.
    x = Conv1D(c1, kernel_size=9, strides=2, activation="relu", padding="same")(inputs)
    x = MaxPooling1D(pool_size=2)(x)
    x = Conv1D(c2, kernel_size=5, strides=2, activation="relu", padding="same")(x)

    for _ in range(blocks):
        x = tiny_transformer_block(x, head_size=head_size, num_heads=num_heads, ff_dim=ff_dim, dropout=dropout)

    x = GlobalAveragePooling1D()(x)
    x = Dense(dense_units, activation="relu")(x)
    x = Dropout(min(dropout + 0.1, 0.3))(x)
    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs, name="tiny_transformer")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def build_tiny_cnn(input_shape, learning_rate):
    inputs = Input(shape=input_shape)
    x = Conv1D(8, kernel_size=7, activation="relu", padding="same")(inputs)
    x = MaxPooling1D(pool_size=2)(x)
    x = Conv1D(12, kernel_size=5, activation="relu", padding="same")(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Conv1D(16, kernel_size=3, activation="relu", padding="same")(x)
    x = GlobalAveragePooling1D()(x)
    x = Dense(20, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs, name="tiny_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def evaluate_predictions(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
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


def find_best_threshold_by_confusion(y_true, y_prob, max_fp_rate=1.0):
    y_true = np.asarray(y_true)
    neg_count = int(np.sum(y_true == 0))
    max_fp = int(np.floor(float(max_fp_rate) * max(neg_count, 1)))

    best = None
    for thr in np.linspace(0.1, 0.9, 81):
        m = evaluate_predictions(y_true, y_prob, threshold=float(thr))
        errors = m["fp"] + m["fn"]
        fp_budget_penalty = 0 if m["fp"] <= max_fp else (m["fp"] - max_fp)
        key = (fp_budget_penalty, errors, m["fn"], -m["f1"], -m["accuracy"], m["fp"])
        if best is None or key < best["key"]:
            best = {
                "threshold": float(thr),
                "metrics": m,
                "errors": int(errors),
                "key": key,
            }
    return best


def representative_dataset(X_calib):
    for i in range(min(len(X_calib), 200)):
        yield [X_calib[i : i + 1].astype(np.float32)]


def export_tflite(model, model_name, out_dir, X_calib):
    float_path = os.path.join(out_dir, f"{model_name}.tflite")
    int8_path = os.path.join(out_dir, f"{model_name}_int8.tflite")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open(float_path, "wb") as f:
        f.write(tflite_model)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_dataset(X_calib)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_int8 = converter.convert()
    with open(int8_path, "wb") as f:
        f.write(tflite_int8)

    return float_path, int8_path


def train_and_compare(args):
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    X, y = create_bidmc_windows_from_csv(
        bidmc_csv_dir=args.bidmc_csv_dir,
        window_size=args.window_size,
        fs=args.fs,
        max_records=None,
        low_hr=args.low_hr,
        high_hr=args.high_hr,
    )

    print("Dataset shape:", X.shape, y.shape)
    print("Label distribution:", np.bincount(y))

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=args.seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=args.seed, stratify=y_temp
    )

    class_weights = compute_class_weights(y_train)
    print("Class weights:", class_weights)

    model_builders = {
        "tiny_cnn": lambda: build_tiny_cnn(X.shape[1:], args.learning_rate),
        "tiny_transformer": lambda: build_tiny_transformer(
            X.shape[1:], max(args.learning_rate * (0.22 if args.transformer_profile == "esp32_safe" else 0.35), 5e-5), profile=args.transformer_profile
        ),
    }
    requested = [m.strip() for m in args.models.split(",") if m.strip()]
    models = {name: model_builders[name]() for name in requested if name in model_builders}
    if not models:
        raise ValueError("No valid models selected. Use --models tiny_cnn,tiny_transformer")

    rows = []

    for name, model in models.items():
        print(f"\nTraining {name}...")
        early = EarlyStopping(monitor="val_auc", mode="max", patience=10, restore_best_weights=True)
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_auc", mode="max", factor=0.5, patience=4, min_lr=1e-6, verbose=1
        )
        callbacks = [] if args.disable_early_stopping else [early]
        if not args.disable_early_stopping:
            callbacks.append(reduce_lr)

        X_fit = X_train
        y_fit = y_train
        class_weight_fit = class_weights

        if name == "tiny_transformer":
            X_fit, y_fit = oversample_minority(X_train, y_train, seed=args.seed)
            class_weight_fit = compute_class_weights(y_fit)
            # Slight extra emphasis on positive class to avoid all-negative collapse.
            class_weight_fit[1] = class_weight_fit.get(1, 1.0) * 1.35
            print("Transformer training set after oversampling:", X_fit.shape, np.bincount(y_fit))
            print("Transformer class weights:", class_weight_fit)

        history = model.fit(
            X_fit,
            y_fit,
            validation_data=(X_val, y_val),
            epochs=args.epochs,
            batch_size=args.batch_size,
            class_weight=class_weight_fit,
            callbacks=callbacks,
            verbose=1,
        )

        keras_path = os.path.join(args.out_dir, f"{name}.keras")
        model.save(keras_path)

        y_val_prob = model.predict(X_val, verbose=0).ravel()
        if name == "tiny_transformer":
            if args.transformer_profile == "strong":
                max_fp_rate = 0.0
            elif args.transformer_profile == "compact":
                max_fp_rate = 0.04
            elif args.transformer_profile == "esp32_safe":
                max_fp_rate = 0.06
            else:
                max_fp_rate = 0.03
        else:
            max_fp_rate = 1.0

        thr_best = find_best_threshold_by_confusion(y_val, y_val_prob, max_fp_rate=max_fp_rate)
        best_threshold = thr_best["threshold"]

        y_prob = model.predict(X_test, verbose=0).ravel()
        metrics = evaluate_predictions(y_test, y_prob, threshold=best_threshold)

        float_tflite_path, int8_tflite_path = export_tflite(model, name, args.out_dir, X_train)

        rows.append(
            {
                "model": name,
                "epochs_trained": len(history.history.get("loss", [])),
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "best_threshold": round(best_threshold, 4),
                "tn": metrics["tn"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "tp": metrics["tp"],
                "params": int(model.count_params()),
                "keras_size_kb": round(os.path.getsize(keras_path) / 1024.0, 2),
                "tflite_size_kb": round(os.path.getsize(float_tflite_path) / 1024.0, 2),
                "tflite_int8_size_kb": round(os.path.getsize(int8_tflite_path) / 1024.0, 2),
                "keras_path": keras_path,
                "tflite_path": float_tflite_path,
                "tflite_int8_path": int8_tflite_path,
            }
        )

    df = pd.DataFrame(rows).sort_values(by=["f1", "accuracy"], ascending=False)
    csv_path = os.path.join(args.out_dir, "edge_model_comparison.csv")
    txt_path = os.path.join(args.out_dir, "edge_model_comparison.txt")
    df.to_csv(csv_path, index=False)

    best = df.iloc[0]
    report = []
    report.append("Edge Model Comparison Report")
    report.append("===========================")
    report.append(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    report.append(f"Dataset source: {args.bidmc_csv_dir}")
    report.append(f"Window size: {args.window_size}, FS: {args.fs}")
    report.append("")
    report.append("Summary Table")
    report.append("-------------")
    report.append(df.to_string(index=False))
    report.append("")
    report.append("Recommendation")
    report.append("--------------")
    report.append(
        f"Best by F1/accuracy: {best['model']} | "
        f"F1={best['f1']:.4f}, Accuracy={best['accuracy']:.4f}, "
        f"INT8 size={best['tflite_int8_size_kb']:.2f} KB"
    )
    report.append("For ESP32S deployment, prefer the INT8 TFLite model with lower size and acceptable FN/FP trade-off.")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print("\nSaved comparison CSV:", csv_path)
    print("Saved comparison TXT:", txt_path)
    print("\nTop result:")
    print(df.head(1).to_string(index=False))


def main():
    args = parse_args()
    ensure_gpu_or_warn()
    train_and_compare(args)


if __name__ == "__main__":
    main()
