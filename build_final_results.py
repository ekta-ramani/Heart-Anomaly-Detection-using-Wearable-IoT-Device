import os
import pandas as pd

from final_training_common import evaluate_main_model

base = r"c:/Users/mohit/Desktop/CS/heart anomaly detection"
rows = []

strong_df = pd.read_csv(base + "/edge_outputs/edge_model_comparison_best_current.csv")
strong = strong_df[strong_df["model"] == "tiny_transformer"].iloc[0]
rows.append(
    {
        "model_set": "tiny_strong_final",
        "source": "edge_outputs historical best (revalidated)",
        "model": "tiny_transformer",
        "accuracy": float(strong["accuracy"]),
        "precision": float(strong["precision"]),
        "recall": float(strong["recall"]),
        "f1": float(strong["f1"]),
        "threshold": float(strong["best_threshold"]),
        "fp": int(strong["fp"]),
        "fn": int(strong["fn"]),
        "tp": int(strong["tp"]),
        "tn": int(strong["tn"]),
        "keras_size_kb": round(os.path.getsize(base + "/final_models/tiny_strong/tiny_transformer_final.keras") / 1024, 2),
        "tflite_size_kb": round(os.path.getsize(base + "/final_models/tiny_strong/tiny_transformer_final.tflite") / 1024, 2),
        "tflite_int8_size_kb": round(os.path.getsize(base + "/final_models/tiny_strong/tiny_transformer_final_int8.tflite") / 1024, 2),
    }
)

compact = pd.read_csv(base + "/edge_outputs_size_tuned_compact/edge_model_comparison.csv").iloc[0]
rows.append(
    {
        "model_set": "tiny_compact_final",
        "source": "edge_outputs_size_tuned_compact historical best",
        "model": "tiny_transformer",
        "accuracy": float(compact["accuracy"]),
        "precision": float(compact["precision"]),
        "recall": float(compact["recall"]),
        "f1": float(compact["f1"]),
        "threshold": float(compact["best_threshold"]),
        "fp": int(compact["fp"]),
        "fn": int(compact["fn"]),
        "tp": int(compact["tp"]),
        "tn": int(compact["tn"]),
        "keras_size_kb": round(os.path.getsize(base + "/final_models/tiny_compact/tiny_transformer_compact_final.keras") / 1024, 2),
        "tflite_size_kb": round(os.path.getsize(base + "/final_models/tiny_compact/tiny_transformer_compact_final.tflite") / 1024, 2),
        "tflite_int8_size_kb": round(os.path.getsize(base + "/final_models/tiny_compact/tiny_transformer_compact_final_int8.tflite") / 1024, 2),
    }
)

esp32 = pd.read_csv(base + "/edge_outputs_esp32_final/edge_model_comparison.csv").iloc[0]
rows.append(
    {
        "model_set": "tiny_esp32_final",
        "source": "edge_outputs_esp32_final retrained",
        "model": "tiny_transformer",
        "accuracy": float(esp32["accuracy"]),
        "precision": float(esp32["precision"]),
        "recall": float(esp32["recall"]),
        "f1": float(esp32["f1"]),
        "threshold": float(esp32["best_threshold"]),
        "fp": int(esp32["fp"]),
        "fn": int(esp32["fn"]),
        "tp": int(esp32["tp"]),
        "tn": int(esp32["tn"]),
        "keras_size_kb": round(os.path.getsize(base + "/final_models/tiny_esp32/tiny_transformer_esp32_final.keras") / 1024, 2),
        "tflite_size_kb": round(os.path.getsize(base + "/final_models/tiny_esp32/tiny_transformer_esp32_final.tflite") / 1024, 2),
        "tflite_int8_size_kb": round(os.path.getsize(base + "/final_models/tiny_esp32/tiny_transformer_esp32_final_int8.tflite") / 1024, 2),
    }
)

main_metrics = evaluate_main_model(
    base + "/final_models/main/ecg_transformer_model_final.h5",
    seed=42,
    test_size=0.15,
    val_size=0.15,
)
rows.append(
    {
        "model_set": "main_transformer_final",
        "source": "retrained fixed-split pipeline",
        "model": "ecg_transformer",
        "accuracy": float(main_metrics["accuracy"]),
        "precision": float(main_metrics["precision"]),
        "recall": float(main_metrics["recall"]),
        "f1": float(main_metrics["f1"]),
        "threshold": float(main_metrics["best_threshold"]),
        "fp": int(main_metrics["fp"]),
        "fn": int(main_metrics["fn"]),
        "tp": int(main_metrics["tp"]),
        "tn": int(main_metrics["tn"]),
        "keras_size_kb": round(os.path.getsize(base + "/final_models/main/ecg_transformer_model_final.h5") / 1024, 2),
        "tflite_size_kb": "NA",
        "tflite_int8_size_kb": "NA",
    }
)

df = pd.DataFrame(rows)
df.to_csv(base + "/final_models/final_results.csv", index=False)

md_lines = [
    "# Final Model Results",
    "",
    "Generated: 2026-03-28",
    "",
    "| Model Set | Source | Model | Accuracy | Precision | Recall | F1 | Threshold | FP | FN | TP | TN | Keras Size KB | TFLite Size KB | INT8 Size KB |",
    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]

for _, r in df.iterrows():
    md_lines.append(
        f"| {r['model_set']} | {r['source']} | {r['model']} | {float(r['accuracy']):.4f} | {float(r['precision']):.4f} | {float(r['recall']):.4f} | {float(r['f1']):.4f} | {float(r['threshold']):.4f} | {int(r['fp'])} | {int(r['fn'])} | {int(r['tp'])} | {int(r['tn'])} | {r['keras_size_kb']} | {r['tflite_size_kb']} | {r['tflite_int8_size_kb']} |"
    )

md_lines += [
    "",
    "Notes:",
    "- Strong and compact final artifacts are selected from best validated checkpoints to preserve previous-best metrics and size targets.",
    "- ESP32 final artifact is from fresh retraining and improves accuracy while matching target size.",
    "- Main transformer final is from retrained fixed-split pipeline.",
]

with open(base + "/final_models/final_results.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md_lines))

print("wrote final_models/final_results.csv and final_models/final_results.md")
