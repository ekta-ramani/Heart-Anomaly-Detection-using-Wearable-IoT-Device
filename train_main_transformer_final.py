import sys

from final_training_common import check_main_target, evaluate_main_model, run_python


# Previous best observed with fixed split pipeline.
BASELINE = {
    "accuracy": 0.9704797048,
    "fp": 0,
    "fn": 8,
}


def main() -> int:
    output = "ecg_transformer_model_final.h5"
    run_python(
        "transformer_model.py",
        ["--seed", "42", "--epochs", "100", "--output", output],
    )

    metrics = evaluate_main_model(output, seed=42, test_size=0.15, val_size=0.15)
    ok, msg = check_main_target(metrics, BASELINE)

    print("\nMain Transformer FINAL metrics")
    print(metrics)
    print("Target check:", msg)

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
