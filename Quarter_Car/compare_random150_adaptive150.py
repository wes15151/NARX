"""Compare a fresh random-150 design with the saved adaptive-150 design.

Only final models are reconstructed. No EPE acquisition, LOO, or enrichment runs.
"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

import Kriging as kriging
import NARX_LARS as narx
from quarter_car_prediction import initial_y2_history, load_rk4_step, recursive_batch


RANDOM_SEED = 2026
N_TRAIN = 150
BATCH_SIZE = 2000
RUN_DIR = (Path(__file__).resolve().parent / "results" / "expected_prediction_error"
           / "seed_42_initial_100_added_50")
OUTPUT_DIR = RUN_DIR / f"random150_comparison_seed_{RANDOM_SEED}"


def select_structure(indices, inputs, responses, time):
    x = inputs[indices]
    y = responses[:, indices]
    u = x[:, 5] * np.sin(time[:, None] * x[:, 6])
    all_terms = narx.make_narx_terms()
    candidates, _, _ = narx.generate_structure_candidates(y, u, indices, all_terms)
    best, _ = narx.select_narx_model(y, u, all_terms, candidates)
    return all_terms[best["term_indices"]]


def fit_final_model(indices, terms, inputs, responses, time):
    x = inputs[indices]
    coefficients = np.empty((len(terms), len(indices)))
    for column, index in enumerate(indices):
        road = inputs[index, 5] * np.sin(inputs[index, 6] * time)
        design = narx.build_narx_matrix(responses[:, index], road, terms)
        coefficients[:, column] = narx.fit_ols(design, responses[narx.MAX_LAG:, index])
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1.
    scaled = (x - mean) / std
    with redirect_stdout(StringIO()):
        models = kriging.optimize_gp_hyperparameters(
            scaled, coefficients, coefficients.mean(axis=1))
    return {"models": models, "terms": terms, "coefficients": coefficients,
            "training_indices": indices, "scaled_inputs": scaled,
            "input_mean": mean, "input_std": std}


def evaluate_models(fits, inputs, reference, time, initial_state, original_mask):
    held_out = np.ones(len(inputs), dtype=bool)
    for model in fits:
        held_out[model["training_indices"]] = False
    common = np.zeros(len(inputs), dtype=bool)
    failures = np.zeros((len(fits), len(inputs)), dtype=bool)
    norms = np.zeros((len(fits), len(time)))
    restored_adaptive_norm = np.zeros(len(time))
    step = load_rk4_step()
    for first in range(0, len(inputs), BATCH_SIZE):
        end = min(first + BATCH_SIZE, len(inputs))
        x = inputs[first:end]
        history = initial_y2_history(x, time, initial_state, narx.MAX_LAG, step)
        predictions = []
        keep = held_out[first:end].copy()
        for j, model in enumerate(fits):
            a = kriging.predict_narx_coefficients(
                x, model["models"], model["scaled_inputs"],
                model["input_mean"], model["input_std"])
            prediction, failed = recursive_batch(
                x, time, history, model["terms"], a, narx.MAX_LAG)
            predictions.append(prediction)
            failures[j, first:end] = failed
            keep &= ~failed
        actual = reference[:, first:end]
        keep &= np.isfinite(actual).all(axis=0)
        common[first:end] = keep
        with np.errstate(over="ignore", invalid="ignore"):
            for j, prediction in enumerate(predictions):
                difference = prediction[:, keep] - actual[:, keep]
                norms[j] = np.hypot(norms[j], np.hypot.reduce(abs(difference), axis=1))
            # Restore the old validation curve separately to check reconstruction.
            old_keep = original_mask[first:end]
            difference = predictions[1][:, old_keep] - actual[:, old_keep]
            restored_adaptive_norm = np.hypot(
                restored_adaptive_norm, np.hypot.reduce(abs(difference), axis=1))
        print(f"RMSE evaluation: {end:,}/{len(inputs):,}", flush=True)
    if not common.any():
        raise RuntimeError("No common finite held-out trajectory remains.")
    return {
        "rmse": norms / np.sqrt(common.sum()),
        "common_finite_mask": common, "held_out_mask": held_out,
        "failed_masks": failures,
        "restored_adaptive_rmse": restored_adaptive_norm / np.sqrt(original_mask.sum()),
    }


@threadpool_limits.wrap(limits=1, user_api="blas")
def main():
    with np.load(RUN_DIR / "rmse_statistics.npz", allow_pickle=False) as saved:
        initial_indices = saved["initial_training_indices"]
        adaptive_indices = saved["final_training_indices"]
        saved_time = saved["time"]
        count = len(saved["held_out_mask"])
        original_mask = saved["common_finite_mask"]
        adaptive_position = next(
            j for j, label in enumerate(saved["labels"]) if "Adaptive" in str(label))
        saved_adaptive_rmse = saved["rmse"][adaptive_position]
    if len(adaptive_indices) != N_TRAIN:
        raise ValueError("Saved adaptive design must contain 150 training inputs.")
    if not original_mask.any():
        raise ValueError("The saved comparison has no valid validation trajectories.")
    with np.load(narx.DATA_PATH, allow_pickle=False) as data:
        inputs = data["samples"][:count]
        reference = data["y2_all"]
        time = data["time"]
        initial_state = data["initial_state"]
    if len(inputs) != count or not np.array_equal(time, saved_time):
        raise ValueError("Stored population/time grid differs from the saved run.")
    random_indices = np.random.default_rng(RANDOM_SEED).choice(
        count, size=N_TRAIN, replace=False)

    print("Reconstructing adaptive NARX structure from the original initial 100...", flush=True)
    adaptive_terms = select_structure(initial_indices, inputs, reference, time)
    print("Selecting the random-150 NARX structure using all 150 samples...", flush=True)
    random_terms = select_structure(random_indices, inputs, reference, time)
    print("Random 150 NARX terms:")
    narx.print_selected_terms(random_terms)
    print("Adaptive 150 NARX terms:")
    narx.print_selected_terms(adaptive_terms)
    fits = []
    for label, indices, terms in (
        ("Random 150", random_indices, random_terms),
        ("Adaptive 150", adaptive_indices, adaptive_terms),
    ):
        print(f"Fitting final coefficient GPs: {label}", flush=True)
        fits.append(fit_final_model(indices, terms, inputs, reference, time))
    comparison = evaluate_models(fits, inputs, reference, time, initial_state, original_mask)
    difference = np.max(abs(comparison["restored_adaptive_rmse"] - saved_adaptive_rmse))
    print(f"Saved adaptive RMSE reconstruction max absolute difference: {difference:.6e} m")
    labels = ["Random 150", "Adaptive 150"]
    failed_counts = np.count_nonzero(
        comparison["failed_masks"] & comparison["held_out_mask"][None, :], axis=1)
    for label, curve, failed in zip(labels, comparison["rmse"], failed_counts):
        print(f"{label}: final RMSE={curve[-1]:.6e} m; "
              f"time-mean RMSE={curve.mean():.6e} m; nonfinite held-out={failed}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT_DIR / "statistics.npz", time=time, labels=labels, **comparison,
        random_seed=RANDOM_SEED, random_training_indices=random_indices,
        adaptive_training_indices=adaptive_indices, initial_training_indices=initial_indices,
        random_terms=random_terms, adaptive_terms=adaptive_terms,
        saved_adaptive_rmse=saved_adaptive_rmse,
        random_coefficients=fits[0]["coefficients"],
        adaptive_coefficients=fits[1]["coefficients"],
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    for label, curve, style in zip(labels, comparison["rmse"], ("--", "-")):
        ax.plot(time, curve, linestyle=style, label=label)
    ax.set(xlabel="Time (s)", ylabel="Displacement y2 RMSE (m)",
           title=f"Common finite held-out "
                 f"{comparison['common_finite_mask'].sum():,}/{comparison['held_out_mask'].sum():,}")
    ax.grid(alpha=.3)
    ax.legend()
    fig.text(.5, .01, "Nonfinite held-out: " + "; ".join(
        f"{label}: {failed}" for label, failed in zip(labels, failed_counts)), ha="center")
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(OUTPUT_DIR / "time_rmse.png", dpi=180)
    plt.show()
    return comparison


if __name__ == "__main__":
    result = main()
