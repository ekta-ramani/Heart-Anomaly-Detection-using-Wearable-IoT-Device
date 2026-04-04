import os
import math
import argparse
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Conv1D, Dense, Dropout, GlobalAveragePooling1D,
    Input, LayerNormalization, MultiHeadAttention
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


def load_data():
    X = np.load("X.npy")

    y_file = "y.npy" if os.path.exists("y.npy") else "Y.npy"
    y = np.load(y_file)

    X = (X - np.mean(X, axis=1, keepdims=True)) / (np.std(X, axis=1, keepdims=True) + 1e-6)

    X = X[..., np.newaxis]

    return X, y


def oversample_minority(X, y, random_state=42, target_minority_ratio=0.5):
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        return X, y

    minority = int(classes[np.argmin(counts)])
    majority = int(classes[np.argmax(counts)])

    x_min = X[y == minority]
    x_maj = X[y == majority]

    if len(x_min) == 0:
        return X, y

    target_minority_ratio = float(np.clip(target_minority_ratio, 0.05, 0.95))
    current_minority = len(x_min)
    current_majority = len(x_maj)
    current_ratio = current_minority / float(current_minority + current_majority)

    if current_ratio >= target_minority_ratio:
        return X, y

    # Solve for the amount of minority samples required after oversampling:
    # (minority + needed) / (total + needed) = target_ratio
    denom = 1.0 - target_minority_ratio
    if denom <= 0:
        return X, y
    needed = int(math.ceil((target_minority_ratio * (current_minority + current_majority) - current_minority) / denom))

    rng = np.random.default_rng(random_state)
    pick = rng.integers(0, len(x_min), size=needed)

    x_new = np.concatenate([X, x_min[pick]], axis=0)
    y_new = np.concatenate([y, np.full(needed, minority, dtype=y.dtype)], axis=0)

    shuffle_idx = rng.permutation(len(y_new))
    return x_new[shuffle_idx], y_new[shuffle_idx]


def compute_class_weight(y, positive_boost=1.35):
    classes, counts = np.unique(y, return_counts=True)
    total = float(np.sum(counts))
    n_classes = float(len(classes))

    weights = {int(c): total / (n_classes * float(cnt)) for c, cnt in zip(classes, counts)}
    if 1 in weights:
        weights[1] *= float(positive_boost)
    return weights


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


def compute_adaptive_settings(y_train):
    classes, counts = np.unique(y_train, return_counts=True)
    if len(classes) != 2:
        return {
            "target_minority_ratio": 0.5,
            "positive_boost": 1.35,
            "fn_weight": 1.0,
            "max_fp_rate": 1.0,
        }

    class_count = {int(c): int(n) for c, n in zip(classes, counts)}
    n_pos = class_count.get(1, 0)
    n_neg = class_count.get(0, 0)
    total = max(n_pos + n_neg, 1)

    pos_ratio = n_pos / float(total)
    imbalance = (n_neg / float(max(n_pos, 1))) if n_pos > 0 else 1.0

    target_minority_ratio = float(np.clip(pos_ratio + 0.30, 0.38, 0.48))
    positive_boost = float(np.clip(1.10 + 0.40 * math.log1p(imbalance), 1.25, 2.10))
    fn_weight = float(np.clip(1.20 + 0.80 * math.log1p(imbalance), 1.40, 3.00))

    # Keep false positives bounded while favoring lower FN on larger datasets.
    max_fp_rate = float(np.clip(0.015 + 0.03 * pos_ratio, 0.015, 0.05))

    return {
        "target_minority_ratio": target_minority_ratio,
        "positive_boost": positive_boost,
        "fn_weight": fn_weight,
        "max_fp_rate": max_fp_rate,
    }


def find_best_threshold_by_confusion(y_true, y_prob, fn_weight=1.0, max_fp_rate=1.0, target_recall=None):
    y_true = np.asarray(y_true)
    neg_count = int(np.sum(y_true == 0))
    max_fp = int(np.floor(max_fp_rate * max(neg_count, 1)))

    best = None
    best_recall_feasible = None
    for thr in np.linspace(0.1, 0.9, 81):
        m = evaluate_predictions(y_true, y_prob, threshold=float(thr))
        weighted_errors = (m["fp"] + fn_weight * m["fn"])

        # Prefer thresholds under the FP budget first, then optimize weighted errors.
        fp_budget_penalty = 0 if m["fp"] <= max_fp else (m["fp"] - max_fp)
        key = (fp_budget_penalty, weighted_errors, m["fn"], -m["f1"], -m["accuracy"])
        if best is None or key < best["key"]:
            best = {
                "threshold": float(thr),
                "metrics": m,
                "errors": float(weighted_errors),
                "key": key,
            }

        if target_recall is not None and m["recall"] >= float(target_recall):
            recall_key = (m["fp"], weighted_errors, m["fn"], -m["f1"], -m["accuracy"])
            if best_recall_feasible is None or recall_key < best_recall_feasible["key"]:
                best_recall_feasible = {
                    "threshold": float(thr),
                    "metrics": m,
                    "errors": float(weighted_errors),
                    "key": recall_key,
                }
    return best_recall_feasible if best_recall_feasible is not None else best


def parse_args():
    parser = argparse.ArgumentParser(description="Train full ECG transformer with tiny-transformer training strategy")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    # Fractions are absolute portions of the full dataset.
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--positive-weight-boost", type=float, default=1.35)
    parser.add_argument("--target-minority-ratio", type=float, default=None)
    parser.add_argument("--adaptive-threshold", action="store_true")
    parser.add_argument("--adaptive-balance", action="store_true")
    parser.add_argument("--target-recall", type=float, default=None)
    parser.add_argument("--output", default="ecg_transformer_model.h5")
    parser.add_argument("--disable-early-stopping", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def transformer_block(x, head_size=32, num_heads=4, ff_dim=96, dropout=0.12):
    attn = MultiHeadAttention(num_heads=num_heads, key_dim=head_size)(x, x)
    attn = Dropout(dropout)(attn)
    x = LayerNormalization()(x + attn)

    ff = Dense(ff_dim, activation="relu")(x)
    ff = Dropout(dropout)(ff)
    ff = Dense(x.shape[-1])(ff)

    return LayerNormalization()(x + ff)

def build_model(input_shape, learning_rate=1e-4):
    inputs = Input(shape=input_shape)

    # Stronger sequence encoder: conv projection + deeper attention stack.
    x = Conv1D(24, kernel_size=9, strides=2, activation="relu", padding="same")(inputs)
    x = Conv1D(32, kernel_size=5, strides=2, activation="relu", padding="same")(x)

    x = transformer_block(x)
    x = transformer_block(x)
    x = transformer_block(x)

    x = GlobalAveragePooling1D()(x)

    x = Dense(96, activation="relu")(x)
    x = Dropout(0.3)(x)

    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )

    return model

def main():
    args = parse_args()
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    if args.test_size <= 0 or args.val_size <= 0:
        raise ValueError("--test-size and --val-size must be > 0.")
    if args.test_size + args.val_size >= 1.0:
        raise ValueError("--test-size + --val-size must be < 1.0.")

    X, y = load_data()

    print("Shape X:", X.shape)
    print("Shape y:", y.shape)
    print("Label distribution:", np.bincount(y))

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    # Convert absolute validation fraction to the relative fraction of the
    # remaining non-test set so users can reason in full-dataset percentages.
    relative_val_size = args.val_size / (1.0 - args.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_val_size,
        random_state=args.seed,
        stratify=y_temp,
    )

    print(
        "Split sizes -> "
        f"train: {len(y_train)}, val: {len(y_val)}, test: {len(y_test)}"
    )

    adaptive = compute_adaptive_settings(y_train)

    target_ratio = args.target_minority_ratio
    if target_ratio is None:
        target_ratio = adaptive["target_minority_ratio"] if args.adaptive_balance else 0.5

    positive_weight_boost = args.positive_weight_boost
    if args.adaptive_balance:
        positive_weight_boost = max(positive_weight_boost, adaptive["positive_boost"])

    fn_weight = adaptive["fn_weight"] if args.adaptive_threshold else 1.0
    max_fp_rate = adaptive["max_fp_rate"] if args.adaptive_threshold else 1.0
    target_recall = args.target_recall
    if target_recall is None and args.adaptive_threshold:
        target_recall = 0.97

    print("\nAdaptive settings from training split:")
    print("target_minority_ratio:", round(float(adaptive["target_minority_ratio"]), 4))
    print("positive_boost:", round(float(adaptive["positive_boost"]), 4))
    print("fn_weight:", round(float(adaptive["fn_weight"]), 4))
    print("max_fp_rate:", round(float(adaptive["max_fp_rate"]), 4))
    print("\nUsing settings:")
    print("target_minority_ratio:", round(float(target_ratio), 4))
    print("positive_weight_boost:", round(float(positive_weight_boost), 4))
    print("adaptive_threshold:", bool(args.adaptive_threshold))
    print("target_recall:", None if target_recall is None else round(float(target_recall), 4))

    X_train_os, y_train_os = oversample_minority(
        X_train,
        y_train,
        random_state=args.seed,
        target_minority_ratio=target_ratio,
    )
    class_weight = compute_class_weight(y_train_os, positive_boost=positive_weight_boost)

    model = build_model(input_shape=X.shape[1:], learning_rate=args.learning_rate)
    model.summary()

    early_stop = EarlyStopping(monitor="val_auc", mode="max", patience=10, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(
        monitor="val_auc", mode="max", factor=0.5, patience=4, min_lr=1e-6, verbose=1
    )
    callbacks = [] if args.disable_early_stopping else [early_stop, reduce_lr]

    model.fit(
        X_train_os,
        y_train_os,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1,
    )

    loss, acc, auc = model.evaluate(X_test, y_test)
    print("\nKeras Accuracy:", acc)
    print("AUC:", auc)


    y_prob = model.predict(X_test, verbose=0).ravel()

    val_prob = model.predict(X_val, verbose=0).ravel()
    threshold_result = find_best_threshold_by_confusion(
        y_val,
        val_prob,
        fn_weight=fn_weight,
        max_fp_rate=max_fp_rate,
        target_recall=target_recall,
    )
    best_threshold = threshold_result["threshold"]

    print("\nBest Threshold:", best_threshold)

    metrics = evaluate_predictions(y_test, y_prob, threshold=best_threshold)

    print("\nDetailed Metrics:")
    print("TP:", metrics["tp"], "TN:", metrics["tn"], "FP:", metrics["fp"], "FN:", metrics["fn"])
    print("Accuracy:", metrics["accuracy"])
    print("Precision:", metrics["precision"])
    print("Recall:", metrics["recall"])
    print("F1 Score:", metrics["f1"])

    model.save(args.output)
    print("\nModel saved as", args.output)

if __name__ == "__main__":
    main()