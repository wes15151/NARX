"""Compare initial, saved EPE and random enrichment models; no EPE search runs."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

import adaptive_expected_prediction_error as epe
import Kriging as kriging
import NARX_LARS as narx
from quarter_car_prediction import initial_y2_history, load_rk4_step, recursive_batch


RANDOM_SEED = 2026
RUN_DIR = epe.OUTPUT_DIR / "seed_42_initial_100_added_10"


@threadpool_limits.wrap(limits=1, user_api="blas")
def main():
    with np.load(RUN_DIR / "rmse_statistics.npz", allow_pickle=False) as saved:
        initial_indices = saved["initial_training_indices"]
        adaptive_indices = saved["final_training_indices"]
        old_common = saved["common_finite_mask"]
        old_adaptive_rmse = saved["rmse"][1]
        saved_time = saved["time"]
    with np.load(epe.DATA_PATH, allow_pickle=False) as data:
        time = data["time"]
        inputs = data["samples"][:len(old_common)]
        reference = data["y2_all"]
        initial_state = data["initial_state"]
    if not np.array_equal(time, saved_time):
        raise ValueError("Reference time grid differs from the saved experiment.")
    additions = len(adaptive_indices) - len(initial_indices)
    unused = np.setdiff1d(np.arange(len(inputs)), initial_indices)
    extra = np.random.default_rng(RANDOM_SEED).choice(unused, additions, replace=False)
    random_indices = np.r_[initial_indices, extra]
    all_terms = narx.make_narx_terms()
    initial_y = reference[:, initial_indices]
    initial_x = inputs[initial_indices]
    initial_u = initial_x[:, 5] * np.sin(time[:, None] * initial_x[:, 6])
    print("Reconstructing the original fixed NARX structure from the initial 100...", flush=True)
    candidates, _, _ = narx.generate_structure_candidates(
        initial_y, initial_u, initial_indices, all_terms)
    best, _ = narx.select_narx_model(initial_y, initial_u, all_terms, candidates)
    terms = all_terms[best["term_indices"]]
    narx.print_selected_terms(terms)
    fitted = []
    labels = [f"Initial {len(initial_indices)}",
              f"Adaptive {len(initial_indices)} + {additions}",
              f"Random {len(initial_indices)} + {additions}"]
    for label, indices in zip(labels, (initial_indices, adaptive_indices, random_indices)):
        x = inputs[indices]
        a = np.empty((len(terms), len(indices)))
        for column, index in enumerate(indices):
            u = inputs[index, 5] * np.sin(inputs[index, 6] * time)
            design = narx.build_narx_matrix(reference[:, index], u, terms)
            a[:, column] = narx.fit_ols(design, reference[narx.MAX_LAG:, index])
        mean, std = x.mean(axis=0), x.std(axis=0)
        std[std == 0] = 1.
        scaled = (x - mean) / std
        print(f"Fitting final coefficient GPs: {label}", flush=True)
        with redirect_stdout(StringIO()):
            models = kriging.optimize_gp_hyperparameters(scaled, a, a.mean(axis=1))
        fitted.append((models, scaled, mean, std))

    held_out = np.ones(len(inputs), dtype=bool)
    held_out[np.union1d(random_indices, adaptive_indices)] = False
    common = np.zeros(len(inputs), dtype=bool)
    failures = np.zeros((len(labels), len(inputs)), dtype=bool)
    norms = np.zeros((len(labels), len(time)))
    reconstruction_norm = np.zeros(len(time))
    step = load_rk4_step()
    for first in range(0, len(inputs), epe.PREDICTION_BATCH_SIZE):
        end = min(first + epe.PREDICTION_BATCH_SIZE, len(inputs))
        x = inputs[first:end]
        history = initial_y2_history(x, time, initial_state, narx.MAX_LAG, step)
        keep = held_out[first:end].copy()
        predictions = []
        for j, (models, scaled, mean, std) in enumerate(fitted):
            a = kriging.predict_narx_coefficients(x, models, scaled, mean, std)
            y, failed = recursive_batch(x, time, history, terms, a, narx.MAX_LAG)
            predictions.append(y)
            failures[j, first:end] = failed
            keep &= ~failed
        actual = reference[:, first:end]
        keep &= np.isfinite(actual).all(axis=0)
        common[first:end] = keep
        with np.errstate(over="ignore", invalid="ignore"):
            for j, prediction in enumerate(predictions):
                difference = prediction[:, keep] - actual[:, keep]
                norms[j] = np.hypot(norms[j], np.hypot.reduce(abs(difference), axis=1))
            original = old_common[first:end]
            difference = predictions[1][:, original] - actual[:, original]
            reconstruction_norm = np.hypot(
                reconstruction_norm, np.hypot.reduce(abs(difference), axis=1))
        print(f"Comparison: {end:,}/{len(inputs):,}", flush=True)
    if not common.any():
        raise RuntimeError("No common finite held-out trajectory.")
    rmse = norms / np.sqrt(common.sum())
    restored_rmse = reconstruction_norm / np.sqrt(old_common.sum())
    print("Adaptive RMSE reconstruction max absolute difference:",
          np.max(abs(restored_rmse - old_adaptive_rmse)), flush=True)
    for label, curve, failed in zip(labels, rmse, failures):
        print(f"{label}: final RMSE={curve[-1]:.6e}; "
              f"nonfinite held-out={np.count_nonzero(failed & held_out)}", flush=True)
    np.savez(RUN_DIR / "random_vs_adaptive_statistics.npz",
             time=time, rmse=rmse, labels=labels, common_finite_mask=common,
             held_out_mask=held_out, failed_masks=failures, random_seed=RANDOM_SEED,
             random_training_indices=random_indices, adaptive_training_indices=adaptive_indices,
             terms=terms, restored_adaptive_rmse=restored_rmse)
    fig, ax = plt.subplots(figsize=(11, 6))
    for label, curve, style in zip(labels, rmse, (":", "-", "--")):
        ax.plot(time, curve, linestyle=style, label=label)
    ax.set(xlabel="Time (s)", ylabel="Displacement y2 RMSE (m)",
           title=f"Common finite held-out {common.sum():,}/{held_out.sum():,}")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RUN_DIR / "random_vs_adaptive_rmse.png", dpi=180)
    plt.show()


if __name__ == "__main__":
    main()
