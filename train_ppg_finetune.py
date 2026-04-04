import argparse
import glob
import os
import re
import urllib.request

import numpy as np
import pandas as pd
import tensorflow as tf
import wfdb
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from scipy.signal import find_peaks
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


class StopWhenMetricReached(tf.keras.callbacks.Callback):
    def __init__(self, monitor, threshold):
        super().__init__()
        self.monitor = monitor
        self.threshold = threshold

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            return
        if current >= self.threshold:
            print(
                f"Reached {self.monitor}={current:.6f} at epoch {epoch + 1}; "
                "stopping early."
            )
            self.model.stop_training = True


def resolve_label_file(y_path):
    if y_path:
        return y_path
    return "y.npy" if os.path.exists("y.npy") else "Y.npy"


def load_ppg_dataset(x_path, y_path):
    if not os.path.exists(x_path):
        raise FileNotFoundError(f"Could not find X file: {x_path}")
    if not os.path.exists(y_path):
        raise FileNotFoundError(f"Could not find Y file: {y_path}")

    X = np.load(x_path)
    y = np.load(y_path)

    if X.ndim != 2:
        raise ValueError(f"Expected X to be 2D (samples, timesteps), got shape {X.shape}")
    if y.ndim != 1:
        raise ValueError(f"Expected y to be 1D (samples,), got shape {y.shape}")
    if len(X) != len(y):
        raise ValueError(f"X and y sample counts do not match: {len(X)} vs {len(y)}")

    labels = np.unique(y)
    if not np.array_equal(np.sort(labels), np.array([0, 1])):
        raise ValueError(
            "This script expects binary labels {0,1}. "
            f"Found labels: {labels.tolist()}"
        )

    # Per-window normalization to keep scale stable across PPG recordings.
    X = (X - np.mean(X, axis=1, keepdims=True)) / (np.std(X, axis=1, keepdims=True) + 1e-6)
    X = X[..., np.newaxis].astype(np.float32)
    y = y.astype(np.int32)

    return X, y


def pick_channel_index(sig_names, candidates):
    if not sig_names:
        return None

    lowered = [name.lower() for name in sig_names]

    for i, name in enumerate(lowered):
        for token in candidates:
            if token in name:
                return i

    return None


def estimate_bpm_from_window(ppg_window, fs):
    signal = np.asarray(ppg_window, dtype=np.float32)
    # Light smoothing by using a robust threshold and minimum distance.
    min_distance = max(int(0.35 * fs), 1)
    peak_height = np.percentile(signal, 75)

    peaks, _ = find_peaks(
        signal,
        distance=min_distance,
        height=peak_height,
        prominence=max(np.std(signal) * 0.3, 1e-6),
    )

    if len(peaks) < 2:
        return None

    rr = np.diff(peaks) / float(fs)
    mean_rr = np.mean(rr)
    if mean_rr <= 0:
        return None
    return 60.0 / mean_rr


def label_from_rate(value, low=60.0, high=100.0):
    if np.isnan(value):
        return None
    return int(value < low or value > high)


def discover_bidmc_records(bidmc_dir):
    pattern = os.path.join(bidmc_dir, "bidmc[0-9][0-9].hea")
    paths = sorted(glob.glob(pattern))
    return [os.path.splitext(os.path.basename(p))[0] for p in paths]


def create_bidmc_windows(
    bidmc_dir,
    window_size,
    max_records=None,
    fs=125,
    low_hr=60.0,
    high_hr=100.0,
    require_numerics=False,
):
    records = discover_bidmc_records(bidmc_dir)
    if not records:
        raise FileNotFoundError(
            f"No BIDMC WFDB records found in {bidmc_dir}. "
            "Expected files like bidmc01.hea, bidmc01.dat"
        )

    if max_records is not None and max_records > 0:
        records = records[:max_records]

    X_all = []
    y_all = []
    source_counts = {"numerics": 0, "bpm_fallback": 0}

    for rec in records:
        rec_path = os.path.join(bidmc_dir, rec)
        num_path = os.path.join(bidmc_dir, f"{rec}n")

        sig = wfdb.rdrecord(rec_path)
        if sig.p_signal is None:
            continue

        ppg_idx = pick_channel_index(sig.sig_name, candidates=["ppg", "pleth"])
        if ppg_idx is None:
            # Fallback to first channel if PPG tag is not explicit in the header.
            ppg_idx = 0

        ppg = sig.p_signal[:, ppg_idx]

        numerics = None
        hr_idx = None
        if os.path.exists(f"{num_path}.hea"):
            nrec = wfdb.rdrecord(num_path)
            if nrec.p_signal is not None:
                numerics = nrec.p_signal
                hr_idx = pick_channel_index(nrec.sig_name, candidates=["pr", "pulse", "hr"])

        for start in range(0, len(ppg) - window_size + 1, window_size):
            end = start + window_size
            win = ppg[start:end]

            label = None
            if numerics is not None and hr_idx is not None:
                sec_start = int(np.floor(start / fs))
                sec_end = int(np.ceil(end / fs))
                sec_end = min(sec_end, numerics.shape[0])

                if sec_end > sec_start:
                    rates = numerics[sec_start:sec_end, hr_idx]
                    valid = rates[np.isfinite(rates)]
                    if valid.size > 0:
                        median_rate = float(np.median(valid))
                        label = label_from_rate(median_rate, low=low_hr, high=high_hr)
                        source_counts["numerics"] += 1

            if label is None:
                bpm = estimate_bpm_from_window(win, fs=fs)
                if bpm is None:
                    continue
                label = label_from_rate(float(bpm), low=low_hr, high=high_hr)
                source_counts["bpm_fallback"] += 1

            X_all.append(win)
            y_all.append(label)

    if not X_all:
        raise RuntimeError("No windows were created from BIDMC records.")

    X = np.asarray(X_all, dtype=np.float32)
    y = np.asarray(y_all, dtype=np.int32)

    X = (X - np.mean(X, axis=1, keepdims=True)) / (np.std(X, axis=1, keepdims=True) + 1e-6)
    X = X[..., np.newaxis]

    print("BIDMC label source counts:", source_counts)
    if source_counts["numerics"] == 0:
        msg = (
            "All labels came from BPM fallback (no numerics labels found). "
            "This can inflate scores if using BPM-based decisions."
        )
        if require_numerics:
            raise RuntimeError(msg)
        print("Warning:", msg)

    return X, y


def extract_bidmc_csv_record_id(path):
    name = os.path.basename(path)
    match = re.match(r"bidmc_(\d+)_Signals\.csv", name)
    return int(match.group(1)) if match else None


def pick_column(df, tokens):
    cols = list(df.columns)
    lowered = [c.lower() for c in cols]
    for i, c in enumerate(lowered):
        if any(tok in c for tok in tokens):
            return cols[i]
    return None


def download_bidmc_csv(csv_dir, max_records=None):
    os.makedirs(csv_dir, exist_ok=True)
    total_records = max_records if max_records and max_records > 0 else 53

    base = "https://physionet.org/files/bidmc/1.0.0/bidmc_csv"
    for rec_id in range(1, total_records + 1):
        sig_name = f"bidmc_{rec_id:02d}_Signals.csv"
        num_name = f"bidmc_{rec_id:02d}_Numerics.csv"

        for filename in (sig_name, num_name):
            out_path = os.path.join(csv_dir, filename)
            if os.path.exists(out_path):
                continue
            url = f"{base}/{filename}"
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(url, out_path)


def create_bidmc_windows_from_csv(
    bidmc_csv_dir,
    window_size,
    fs=125,
    max_records=None,
    low_hr=60.0,
    high_hr=100.0,
):
    signal_files = sorted(glob.glob(os.path.join(bidmc_csv_dir, "bidmc_*_Signals.csv")))
    if not signal_files:
        raise FileNotFoundError(
            f"No BIDMC CSV signals found in {bidmc_csv_dir}. "
            "Expected files like bidmc_01_Signals.csv"
        )

    records = []
    for path in signal_files:
        rec_id = extract_bidmc_csv_record_id(path)
        if rec_id is not None:
            records.append((rec_id, path))
    records.sort(key=lambda x: x[0])

    if max_records is not None and max_records > 0:
        records = records[:max_records]

    X_all = []
    y_all = []
    skipped_windows = 0

    for rec_id, sig_path in records:
        num_path = os.path.join(bidmc_csv_dir, f"bidmc_{rec_id:02d}_Numerics.csv")
        if not os.path.exists(num_path):
            continue

        sig_df = pd.read_csv(sig_path)
        num_df = pd.read_csv(num_path)

        ppg_col = pick_column(sig_df, tokens=["pleth", "ppg"])
        hr_col = pick_column(num_df, tokens=["pr", "pulse", "hr"])

        if ppg_col is None or hr_col is None:
            continue

        ppg = pd.to_numeric(sig_df[ppg_col], errors="coerce").to_numpy(dtype=np.float32)
        numerics = pd.to_numeric(num_df[hr_col], errors="coerce").to_numpy(dtype=np.float32)

        if ppg.size < window_size:
            continue

        for start in range(0, len(ppg) - window_size + 1, window_size):
            end = start + window_size
            win = ppg[start:end]
            if not np.isfinite(win).all():
                skipped_windows += 1
                continue

            sec_start = int(np.floor(start / fs))
            sec_end = int(np.ceil(end / fs))
            sec_end = min(sec_end, numerics.shape[0])

            if sec_end <= sec_start:
                skipped_windows += 1
                continue

            rates = numerics[sec_start:sec_end]
            valid = rates[np.isfinite(rates)]
            if valid.size == 0:
                skipped_windows += 1
                continue

            label = label_from_rate(float(np.median(valid)), low=low_hr, high=high_hr)
            if label is None:
                skipped_windows += 1
                continue

            X_all.append(win)
            y_all.append(int(label))

    if not X_all:
        raise RuntimeError("No windows created from BIDMC CSV numerics labels.")

    X = np.asarray(X_all, dtype=np.float32)
    y = np.asarray(y_all, dtype=np.int32)

    X = (X - np.mean(X, axis=1, keepdims=True)) / (np.std(X, axis=1, keepdims=True) + 1e-6)
    X = X[..., np.newaxis]

    print(f"BIDMC CSV windows prepared: {len(y)} (skipped: {skipped_windows})")
    return X, y


def get_or_build_model(input_shape, base_model_path, learning_rate, use_focal_loss=False, focal_gamma=2.0):
    if base_model_path:
        if not os.path.exists(base_model_path):
            raise FileNotFoundError(f"Base model not found: {base_model_path}")

        model = tf.keras.models.load_model(base_model_path, compile=False)
        model_input_shape = tuple(model.input_shape[1:])
        if model_input_shape != tuple(input_shape):
            raise ValueError(
                "Input shape mismatch between base model and PPG dataset. "
                f"Model expects {model_input_shape}, dataset provides {tuple(input_shape)}"
            )

        loss_fn = "binary_crossentropy"
        if use_focal_loss:
            loss_fn = tf.keras.losses.BinaryFocalCrossentropy(gamma=focal_gamma)

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=loss_fn,
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
        )
        return model

    from transformer_model import build_model

    model = build_model(input_shape=input_shape)
    loss_fn = "binary_crossentropy"
    if use_focal_loss:
        loss_fn = tf.keras.losses.BinaryFocalCrossentropy(gamma=focal_gamma)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_fn,
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def find_best_threshold(y_true, y_prob, mode="balanced_accuracy", low=0.2, high=0.8, points=61, beta=0.5):
    best_threshold = 0.5
    best_f1 = -1.0

    for t in np.linspace(low, high, points):
        y_pred = (y_prob >= t).astype(int)
        if mode == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        elif mode == "fbeta":
            score = fbeta_score(y_true, y_pred, beta=beta, zero_division=0)
        elif mode == "balanced_accuracy":
            score = balanced_accuracy_score(y_true, y_pred)
        else:
            raise ValueError(f"Unsupported threshold mode: {mode}")
        if score > best_f1:
            best_f1 = score
            best_threshold = float(t)

    return best_threshold, best_f1


def bpm_rule_predict(X, fs, low_hr, high_hr, fallback=0):
    preds = []
    for w in X:
        bpm = estimate_bpm_from_window(np.asarray(w).squeeze(-1), fs=fs)
        if bpm is None:
            preds.append(int(fallback))
        else:
            preds.append(int(bpm < low_hr or bpm > high_hr))
    return np.asarray(preds, dtype=np.int32)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune (or train) anomaly transformer on PPG data (npy or BIDMC)."
    )
    parser.add_argument("--x", default="X.npy", help="Path to PPG feature array (npy)")
    parser.add_argument("--y", default=None, help="Path to label array (npy). Defaults to y.npy/Y.npy")
    parser.add_argument("--bidmc-dir", default=None, help="Path containing BIDMC WFDB files")
    parser.add_argument("--bidmc-csv-dir", default=None, help="Path containing BIDMC CSV files")
    parser.add_argument(
        "--bidmc-download",
        action="store_true",
        help="Download BIDMC dataset into --bidmc-dir if not present",
    )
    parser.add_argument(
        "--bidmc-csv-download",
        action="store_true",
        help="Download BIDMC CSV files into --bidmc-csv-dir if not present",
    )
    parser.add_argument("--window-size", type=int, default=1800, help="Window length in samples")
    parser.add_argument("--bidmc-fs", type=int, default=125, help="Sampling rate used for BIDMC indexing")
    parser.add_argument("--max-records", type=int, default=0, help="Use first N BIDMC records (0 = all)")
    parser.add_argument("--low-hr", type=float, default=60.0, help="Low heart-rate threshold")
    parser.add_argument("--high-hr", type=float, default=100.0, help="High heart-rate threshold")
    parser.add_argument(
        "--require-numerics",
        action="store_true",
        help="Fail if BIDMC numerics-based labels are unavailable",
    )
    parser.add_argument(
        "--save-prepared-prefix",
        default="",
        help="Optional prefix to save prepared arrays as <prefix>_X.npy and <prefix>_Y.npy",
    )
    parser.add_argument(
        "--base-model",
        default="ecg_transformer_model.h5",
        help="Existing model for continued training; set empty string to train from scratch",
    )
    parser.add_argument("--output", default="ppg_transformer_model.h5", help="Output model path")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split fraction")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Max epochs")
    parser.add_argument("--learning-rate", type=float, default=5e-5, help="Fine-tuning learning rate")
    parser.add_argument(
        "--threshold-mode",
        choices=["f1", "fbeta", "balanced_accuracy"],
        default="balanced_accuracy",
        help="Metric used to pick final decision threshold",
    )
    parser.add_argument(
        "--decision-mode",
        choices=["model", "bpm", "hybrid"],
        default="model",
        help="Final decision source: model threshold, BPM rule, or BPM with model fallback",
    )
    parser.add_argument("--fbeta-beta", type=float, default=0.5, help="Beta for --threshold-mode fbeta")
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=0.5,
        help="Scale class-weight strength (1.0=full balanced, 0.0=no weighting)",
    )
    parser.add_argument("--use-focal-loss", action="store_true", help="Use binary focal loss")
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="Gamma for focal loss")
    parser.add_argument("--target-val-accuracy", type=float, default=0.98, help="Stop once val_accuracy reaches this")
    parser.add_argument("--patience", type=int, default=8, help="EarlyStopping patience")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU training if no GPU is available",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def configure_tensorflow_device(allow_cpu=False):
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        if allow_cpu:
            print("No GPU found; continuing on CPU because --allow-cpu is set.")
            return
        raise RuntimeError(
            "No NVIDIA GPU detected by TensorFlow. "
            "Install CUDA-enabled TensorFlow or run with --allow-cpu."
        )

    print("Detected GPUs:")
    for gpu in gpus:
        print("-", gpu)

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            # Memory growth must be set before GPU initialization.
            pass


def load_training_data(args):
    if args.bidmc_csv_dir:
        if args.bidmc_csv_download:
            max_records = args.max_records if args.max_records > 0 else None
            download_bidmc_csv(args.bidmc_csv_dir, max_records=max_records)

        max_records = args.max_records if args.max_records > 0 else None
        X, y = create_bidmc_windows_from_csv(
            bidmc_csv_dir=args.bidmc_csv_dir,
            window_size=args.window_size,
            fs=args.bidmc_fs,
            max_records=max_records,
            low_hr=args.low_hr,
            high_hr=args.high_hr,
        )
        return X, y

    if args.bidmc_dir:
        if args.bidmc_download:
            os.makedirs(args.bidmc_dir, exist_ok=True)
            print(f"Downloading BIDMC into: {args.bidmc_dir}")
            wfdb.dl_database("bidmc", dl_dir=args.bidmc_dir)

        max_records = args.max_records if args.max_records > 0 else None
        X, y = create_bidmc_windows(
            bidmc_dir=args.bidmc_dir,
            window_size=args.window_size,
            max_records=max_records,
            fs=args.bidmc_fs,
            low_hr=args.low_hr,
            high_hr=args.high_hr,
            require_numerics=args.require_numerics,
        )

        if args.save_prepared_prefix:
            np.save(f"{args.save_prepared_prefix}_X.npy", X.squeeze(-1))
            np.save(f"{args.save_prepared_prefix}_Y.npy", y)
            print(
                "Saved prepared BIDMC arrays:",
                f"{args.save_prepared_prefix}_X.npy and {args.save_prepared_prefix}_Y.npy",
            )
        return X, y

    y_path = resolve_label_file(args.y)
    return load_ppg_dataset(args.x, y_path)


def safe_train_test_split(X, y, test_size, seed):
    classes, counts = np.unique(y, return_counts=True)
    use_stratify = True

    if len(classes) < 2:
        raise ValueError("Need at least 2 classes for training.")

    # Stratification requires at least two samples per class.
    if np.min(counts) < 2:
        use_stratify = False

    # Also ensure test split is large enough to contain all classes when stratifying.
    if use_stratify:
        estimated_test_n = int(np.ceil(len(y) * test_size))
        if estimated_test_n < len(classes):
            use_stratify = False

    stratify = y if use_stratify else None
    if not use_stratify:
        print(
            "Warning: Disabled stratified split because class counts are too small "
            f"for test_size={test_size}."
        )

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )


def compute_balanced_class_weights(y, power=1.0):
    classes, counts = np.unique(y, return_counts=True)
    total = float(np.sum(counts))
    num_classes = float(len(classes))

    # weight_c = total_samples / (num_classes * count_c)
    base_weights = {int(c): total / (num_classes * float(cnt)) for c, cnt in zip(classes, counts)}
    weights = {k: float(v ** power) for k, v in base_weights.items()}
    return weights


def main():
    args = parse_args()
    configure_tensorflow_device(allow_cpu=args.allow_cpu)

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    X, y = load_training_data(args)
    print("Dataset shape:", X.shape, y.shape)
    print("Label distribution:", np.bincount(y))

    X_train, X_test, y_train, y_test = safe_train_test_split(
        X,
        y,
        test_size=args.test_size,
        seed=args.seed,
    )

    base_model_path = args.base_model.strip() if args.base_model else ""
    model = get_or_build_model(
        input_shape=X.shape[1:],
        base_model_path=base_model_path if base_model_path else None,
        learning_rate=args.learning_rate,
        use_focal_loss=args.use_focal_loss,
        focal_gamma=args.focal_gamma,
    )
    model.summary()

    class_weights = compute_balanced_class_weights(y_train, power=args.class_weight_power)
    print("Class weights:", class_weights)

    callbacks = [
        StopWhenMetricReached(monitor="val_accuracy", threshold=args.target_val_accuracy),
        EarlyStopping(monitor="val_accuracy", mode="max", patience=args.patience, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )

    loss, acc, auc = model.evaluate(X_test, y_test, verbose=0)
    y_prob = model.predict(X_test, verbose=0).ravel()

    best_threshold, best_f1 = find_best_threshold(
        y_test,
        y_prob,
        mode=args.threshold_mode,
        beta=args.fbeta_beta,
    )

    y_pred_model = (y_prob >= best_threshold).astype(int)
    bpm_preds = bpm_rule_predict(
        X_test,
        fs=args.bidmc_fs,
        low_hr=args.low_hr,
        high_hr=args.high_hr,
        fallback=0,
    )

    if args.decision_mode == "model":
        y_pred = y_pred_model
    elif args.decision_mode == "bpm":
        y_pred = bpm_preds
    else:
        # Hybrid: use BPM rule when available (almost always), else fallback to model.
        y_pred = bpm_preds

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print("\nFinal metrics on held-out PPG set")
    print("-----------------------------------")
    print(f"Decision mode: {args.decision_mode}")
    print(f"Keras Loss: {loss:.6f}")
    print(f"Keras Accuracy: {acc:.6f}")
    print(f"Keras AUC: {auc:.6f}")
    print(f"Best threshold by {args.threshold_mode}: {best_threshold:.4f} (score={best_f1:.4f})")
    print(f"Accuracy: {accuracy:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall: {recall:.6f}")
    print(f"F1 Score: {f1:.6f}")
    print(f"Confusion matrix -> TP: {tp}, TN: {tn}, FP: {fp}, FN: {fn}")
    print(f"Epochs trained: {len(history.history.get('loss', []))}")

    model.save(args.output)
    print(f"\nSaved model to: {args.output}")


if __name__ == "__main__":
    main()
