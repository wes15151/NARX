"""CV-Voronoi adaptive sampling for Kriging-NARX.

Reference: Time history response prediction of stochastic SDOF structures
through Kriging-NARX modeling and adaptive real-time hybrid simulation.

Section 3, Eq. (10): distance in coordinates scaled by each variable's range.
Eq. (11): choose the highest-CV-error populated cell, then its farthest point.
Table 1, step 8: update the NARX structure and coefficient GPs after acquisition.
The requested full-trajectory RMSE replaces the paper's PE/NRMSE indicator.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

import NARX_LARS as narx
from compare_kriging_adaptive import train_baseline, fit_gp, predict_coefficients
from adaptive_expected_prediction_error import assign_voronoi_candidates
from quarter_car_prediction import initial_y2_history, load_rk4_step, recursive_batch


N_POPULATION = 100_000
N_INITIAL = 50
N_ADDITIONS = 50
CHECKPOINT_INTERVAL = 10
PREDICTION_BATCH_SIZE = 2000
RANDOM_BASELINE_SEED = 2026
SEED = 42
UPDATE_NARX_STRUCTURE = True
DATA_PATH = narx.DATA_PATH
OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "cv_voronoi"


@threadpool_limits.wrap(limits=1, user_api="blas")
def calculate_loo_rmse(samples_train, y_train, u_train, terms, coefficients):
    """Refit each leave-one-out GP and evaluate free recursive prediction.

    RMSE_i = sqrt(mean_t((y_i(t) - yhat_{-i}(t))**2)).
    The current NARX structure is held fixed inside each LOO fold.
    """
    n_train = len(samples_train)
    if n_train < 3:
        raise ValueError("LOO requires at least three training samples.")
    errors = np.full(n_train, np.inf)
    for i in range(n_train):
        keep = np.arange(n_train) != i
        x = samples_train[keep]
        mean, std = x.mean(axis=0), x.std(axis=0)
        std[std == 0] = 1.
        fitted = fit_gp(x, coefficients[:, keep], mean, std)
        a = predict_coefficients(fitted, samples_train[i])[0]
        prediction = narx.recursive_narx(
            y_train[:narx.MAX_LAG, i], u_train[:, i], terms, a)
        if prediction is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                error = np.hypot.reduce(abs(prediction - y_train[:, i])) / np.sqrt(len(y_train))
            if np.isfinite(error):
                errors[i] = error
        print(f"LOO {i + 1}/{n_train}: trajectory RMSE={errors[i]:.6e} m", flush=True)
    return errors


def choose_cv_voronoi_point(loo_rmse, partition):
    """Return the farthest unused candidate in the highest-error available cell."""
    if (loo_rmse.ndim != 1 or np.isnan(loo_rmse).any()
            or np.any(loo_rmse < 0)):
        raise ValueError("LOO errors must be a nonnegative vector without NaN.")
    counts = partition["voronoi_cell_counts"]
    if len(counts) != len(loo_rmse):
        raise ValueError("Voronoi cells and LOO errors must have matching training order.")
    if not np.any(counts > 0):
        raise RuntimeError("No unused candidate remains in any Voronoi cell.")
    # A finite candidate pool can leave some cells empty. Rank nonempty cells.
    ranked = np.argsort(-loo_rmse, kind="stable")
    center = int(next(i for i in ranked if counts[i] > 0))
    positions = np.flatnonzero(partition["nearest_training_positions"] == center)
    position = int(positions[np.argmax(partition["nearest_training_distances"][positions])])
    return {
        "candidate_index": int(partition["candidate_indices"][position]),
        "center_training_position": center,
        "center_loo_rmse": float(loo_rmse[center]),
        "distance": float(partition["nearest_training_distances"][position]),
        "cell_candidate_count": int(counts[center]),
    }


def save_model(path, model):
    """Numeric checkpoint of the final GP fits; no pickle required."""
    fitted = model["fitted"]
    gps = fitted["models"]
    np.savez(
        path, time=model["time"], terms=model["terms"],
        initial_state=model["initial_state"],
        coefficients=model["coefficients"], training_indices=model["training_indices"],
        samples_train=model["samples_train"], y_train=model["y_train"],
        u_train=model["u_train"], input_mean=fitted["input_mean"],
        input_std=fitted["input_std"], scaled_inputs=fitted["scaled_inputs"],
        gp_means=[gp["mean"] for gp in gps],
        gp_length_scales=[gp["length_scale"] for gp in gps],
        gp_signal_variances=[gp["signal_variance"] for gp in gps],
        gp_jitters=[gp["jitter"] for gp in gps],
        gp_cholesky=np.stack([gp["cholesky"] for gp in gps]),
        gp_alpha=np.stack([gp["alpha"] for gp in gps]),
        distance_origin=model["distance_origin"], distance_scale=model["distance_scale"],
        structure_updates_enabled=UPDATE_NARX_STRUCTURE, seed=SEED,
    )


@threadpool_limits.wrap(limits=1, user_api="blas")
def compare_checkpoint_rmse(models, labels, samples, responses, output):
    """Evaluate all checkpoints on identical held-out RK4 inputs."""
    time = models[0]["time"]
    held_out = np.ones(len(samples), dtype=bool)
    for model in models:
        if not np.array_equal(time, model["time"]):
            raise ValueError("Checkpoint time grids must match.")
        held_out[model["training_indices"]] = False
    common = np.zeros(len(samples), dtype=bool)
    failed_masks = np.zeros((len(models), len(samples)), dtype=bool)
    norms = np.zeros((len(models), len(time)))
    step = load_rk4_step()
    for first in range(0, len(samples), PREDICTION_BATCH_SIZE):
        end = min(first + PREDICTION_BATCH_SIZE, len(samples))
        inputs = samples[first:end]
        history = initial_y2_history(
            inputs, time, models[0]["initial_state"], narx.MAX_LAG, step)
        actual = responses[:, first:end]
        keep = held_out[first:end] & np.isfinite(actual).all(axis=0)
        predictions = []
        for j, model in enumerate(models):
            coefficients = predict_coefficients(model["fitted"], inputs)
            prediction, failed = recursive_batch(
                inputs, time, history, model["terms"], coefficients, narx.MAX_LAG)
            failed_masks[j, first:end] = failed
            keep &= ~failed
            predictions.append(prediction)
        common[first:end] = keep
        with np.errstate(over="ignore", invalid="ignore"):
            for j, prediction in enumerate(predictions):
                difference = prediction[:, keep] - actual[:, keep]
                norms[j] = np.hypot(
                    norms[j], np.hypot.reduce(abs(difference), axis=1))
        print(f"Checkpoint RMSE: {end:,}/{len(samples):,} inputs", flush=True)
    if not common.any():
        raise RuntimeError("No common finite held-out trajectory remains.")
    rmse = norms / np.sqrt(common.sum())
    failed_counts = np.count_nonzero(failed_masks & held_out[None, :], axis=1)
    # Store training IDs with a size vector so the file needs no object arrays.
    sizes = np.array([len(model["training_indices"]) for model in models])
    indices = np.full((len(models), sizes.max()), -1, dtype=int)
    for j, model in enumerate(models):
        indices[j, :sizes[j]] = model["training_indices"]
    np.savez(
        output / "checkpoint_rmse_statistics.npz", time=time, labels=labels, rmse=rmse,
        training_sizes=sizes, training_indices=indices, held_out_mask=held_out,
        common_finite_mask=common, failed_masks=failed_masks,
        seed=SEED, random_baseline_seed=RANDOM_BASELINE_SEED,
    )
    fig, ax = plt.subplots(figsize=(12, 7))
    for label, curve in zip(labels[:-1], rmse[:-1]):
        ax.plot(time, curve, label=label)
    ax.plot(time, rmse[-1], color="black", linestyle="--",
            linewidth=2, label=labels[-1])
    ax.set(xlabel="Time (s)", ylabel="Displacement y2 RMSE (m)",
           title=f"Common finite held-out {common.sum():,}/{held_out.sum():,}")
    ax.grid(alpha=.3)
    ax.legend(ncol=2)
    footer = "; ".join(f"{label}: {count}" for label, count in zip(labels, failed_counts))
    fig.text(.5, .015, "Nonfinite held-out: " + footer, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, 1))
    fig.savefig(output / "checkpoint_time_rmse.png", dpi=180)
    for label, curve, failed in zip(labels, rmse, failed_counts):
        print(f"{label}: final RMSE={curve[-1]:.6e} m; "
              f"time-mean RMSE={curve.mean():.6e} m; nonfinite held-out={failed}")
    plt.show()
    return {"time": time, "labels": labels, "rmse": rmse,
            "common_finite_mask": common, "failed_counts": failed_counts}


@threadpool_limits.wrap(limits=1, user_api="blas")
def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"RK4 reference data not found: {DATA_PATH}")
    if not 3 <= N_INITIAL <= N_POPULATION:
        raise ValueError("Require 3 <= N_INITIAL <= N_POPULATION.")
    if not 0 <= N_ADDITIONS <= N_POPULATION - N_INITIAL:
        raise ValueError("N_ADDITIONS exceeds the unused candidate population.")
    if CHECKPOINT_INTERVAL <= 0:
        raise ValueError("CHECKPOINT_INTERVAL must be positive.")
    with np.load(DATA_PATH, allow_pickle=False) as data:
        time = data["time"]
        samples = data["samples"][:N_POPULATION]
        if len(samples) != N_POPULATION:
            raise ValueError("The reference file contains fewer than 100,000 inputs.")
        responses = data["y2_all"]
        initial_state = data["initial_state"]
    training_indices = np.random.default_rng(SEED).choice(
        N_POPULATION, N_INITIAL, replace=False)
    x_train = samples[training_indices]
    y_train = responses[:, training_indices]
    u_train = x_train[:, 5] * np.sin(time[:, None] * x_train[:, 6])
    terms, coefficients, fitted = train_baseline(
        x_train, y_train, time, training_indices)
    # Eq. (10) uses bounds rather than GP length scales or standard deviations.
    # Gaussian marginals have unbounded support; use this fixed finite pool's range.
    distance_origin = samples.min(axis=0)
    distance_scale = samples.max(axis=0) - distance_origin
    distance_scale[distance_scale == 0] = 1.
    model = {
        "time": time, "initial_state": initial_state, "training_indices": training_indices,
        "samples_train": x_train, "y_train": y_train, "u_train": u_train,
        "terms": terms, "coefficients": coefficients, "fitted": fitted,
        "distance_origin": distance_origin, "distance_scale": distance_scale,
    }
    output = OUTPUT_DIR / f"seed_{SEED}_initial_{N_INITIAL}_added_{N_ADDITIONS}"
    output.mkdir(parents=True, exist_ok=True)
    save_model(output / f"model_N{N_INITIAL}.npz", model)
    checkpoint_models = [model]
    sampling_history = []
    for step in range(N_ADDITIONS):
        loo_rmse = calculate_loo_rmse(
            model["samples_train"], model["y_train"], model["u_train"],
            model["terms"], model["coefficients"])
        partition = assign_voronoi_candidates(
            samples, model["training_indices"], distance_origin, distance_scale)
        selection = choose_cv_voronoi_point(loo_rmse, partition)
        center = selection["center_training_position"]
        selection["center_training_index"] = int(model["training_indices"][center])
        index = selection["candidate_index"]
        print(f"CV-Voronoi {step + 1}/{N_ADDITIONS}: center index="
              f"{selection['center_training_index']}, LOO RMSE="
              f"{selection['center_loo_rmse']:.6e}, added index={index}, "
              f"range-normalized distance={selection['distance']:.6e}", flush=True)

        # Only the selected new response enters the next training set.
        indices = np.r_[model["training_indices"], index]
        x_train = samples[indices]
        y_train = np.column_stack((model["y_train"], responses[:, index]))
        u_train = x_train[:, 5] * np.sin(time[:, None] * x_train[:, 6])
        if UPDATE_NARX_STRUCTURE:
            terms, coefficients, fitted = train_baseline(
                x_train, y_train, time, indices, previous_terms=model["terms"])
        else:
            terms = model["terms"]
            design = narx.build_narx_matrix(
                responses[:, index], u_train[:, -1], terms)
            a = narx.fit_ols(design, responses[narx.MAX_LAG:, index])
            coefficients = np.column_stack((model["coefficients"], a))
            mean, std = x_train.mean(axis=0), x_train.std(axis=0)
            std[std == 0] = 1.
            fitted = fit_gp(x_train, coefficients, mean, std)
        np.savez(
            output / f"selection_{step + 1:03d}.npz",
            training_indices_before=model["training_indices"], loo_rmse=loo_rmse,
            cell_counts=partition["voronoi_cell_counts"], **selection,
            distance_origin=distance_origin, distance_scale=distance_scale,
        )
        sampling_history.append(selection)
        model = {
            **model, "training_indices": indices, "samples_train": x_train,
            "y_train": y_train, "u_train": u_train, "terms": terms,
            "coefficients": coefficients, "fitted": fitted,
        }
        save_model(output / f"model_N{len(indices)}.npz", model)
        if (step + 1) % CHECKPOINT_INTERVAL == 0 or step + 1 == N_ADDITIONS:
            checkpoint_models.append(model)
    # Keep the last pre-addition LOO/partition explicitly separate from the final GP.
    if N_ADDITIONS:
        model["last_loo_rmse"] = loo_rmse
        model["last_partition"] = partition
    model["sampling_history"] = sampling_history
    print(f"CV-Voronoi training completed: {len(model['training_indices'])} samples.")
    # Independent one-stage random design with the same final simulation budget.
    random_indices = np.random.default_rng(RANDOM_BASELINE_SEED).choice(
        N_POPULATION, N_INITIAL + N_ADDITIONS, replace=False)
    random_x = samples[random_indices]
    random_y = responses[:, random_indices]
    random_u = random_x[:, 5] * np.sin(time[:, None] * random_x[:, 6])
    print(f"Training independent Random {len(random_indices)} baseline...", flush=True)
    random_terms, random_a, random_gp = train_baseline(
        random_x, random_y, time, random_indices)
    random_model = {
        "time": time, "initial_state": initial_state, "training_indices": random_indices,
        "samples_train": random_x, "y_train": random_y, "u_train": random_u,
        "terms": random_terms, "coefficients": random_a, "fitted": random_gp,
        "distance_origin": distance_origin, "distance_scale": distance_scale,
    }
    save_model(output / "random_baseline_model.npz", random_model)
    labels = [f"CV-Voronoi N={len(checkpoint['training_indices'])}"
              for checkpoint in checkpoint_models]
    labels.append(f"Random N={len(random_indices)}")
    model["comparison"] = compare_checkpoint_rmse(
        [*checkpoint_models, random_model], labels, samples, responses, output)
    return model


if __name__ == "__main__":
    result = main()
