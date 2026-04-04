import sys

from final_training_common import check_edge_target, load_edge_metrics, run_python


BASELINE = {
    "accuracy": 0.9544,
    "fp": 8,
    "fn": 4,
    "tflite_int8_size_kb": 34.84,
}


def main() -> int:
    out_dir = "edge_outputs_compact_final"
    run_python(
        "train_edge_models.py",
        [
            "--models",
            "tiny_transformer",
            "--transformer-profile",
            "compact",
            "--epochs",
            "70",
            "--batch-size",
            "16",
            "--out-dir",
            out_dir,
            "--seed",
            "42",
        ],
    )

    metrics = load_edge_metrics(f"{out_dir}/edge_model_comparison.csv", model_name="tiny_transformer")
    ok, msg = check_edge_target(metrics, BASELINE)

    print("\nTiny Transformer COMPACT FINAL metrics")
    print(metrics)
    print("Target check:", msg)

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
