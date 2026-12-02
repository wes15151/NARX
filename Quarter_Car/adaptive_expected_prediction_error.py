"""An adaptive sampling approach for Kriging metamodeling by
maximizing expected prediction error.
"""
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits

import Kriging as kriging
import NARX_LARS as narx
from quarter_car_prediction import initial_y2_history, load_rk4_step, recursive_batch


N_POPULATION = 100_000
N_TRAIN = 100
N_ADDITIONS = 50
RMSE_CHECKPOINT_INTERVAL = 10
SEED = 42
RANDOM_ADDITION_SEED = 2026
PREDICTION_BATCH_SIZE = 2000
EPE_ALPHA = 0.5
NORMAL_MEAN = np.array([2000., 2000., 20., 40., 600.])
NORMAL_STD = np.array([200., 200., 2., 4., 60.])
AMPLITUDE_BOUNDS = (0.09, 0.11)
OMEGA_BOUNDS = (1.8 * np.pi, 2.2 * np.pi)
DATA_PATH = Path(__file__).resolve().parent.parent / "PCE_NARX" / "quarter_car_data.npz"
OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "expected_prediction_error"


def assign_voronoi_candidates(samples, training_indices, input_mean, input_std):
    """Assign unused population points to Voronoi cells in standardized space.

    Cell IDs are positions in training_indices, preserving coefficient-column order.
    """
    training_indices = np.asarray(training_indices, dtype=int)
    if training_indices.ndim != 1 or len(training_indices) == 0:
        raise ValueError("At least one training index is required.")
    if (np.any(training_indices < 0) or np.any(training_indices >= len(samples))
            or len(np.unique(training_indices)) != len(training_indices)):
        raise ValueError("Training indices must be distinct valid population indices.")
    if np.any(input_std <= 0):
        raise ValueError("Input standard deviations must be positive.")

    unused = np.ones(len(samples), dtype=bool)
    unused[training_indices] = False
    candidate_indices = np.flatnonzero(unused)
    training_scaled = (samples[training_indices] - input_mean) / input_std
    candidate_scaled = (samples[candidate_indices] - input_mean) / input_std
    tree = cKDTree(training_scaled)
    distances, cell_ids = tree.query(candidate_scaled, k=1, p=2, eps=0)
    return {
        "candidate_indices": candidate_indices,
        "nearest_training_positions": cell_ids,
        "nearest_training_indices": training_indices[cell_ids],
        "nearest_training_distances": distances,
        "voronoi_cell_counts": np.bincount(cell_ids, minlength=len(training_indices)),
    }


@threadpool_limits.wrap(limits=1, user_api="blas")
def calculate_trajectory_loo(samples_train, y_train, u_train, terms, coefficients):
    """Refit the coefficient GPs for each held-out trajectory, keeping terms fixed."""
    n_train = len(samples_train)
    if n_train < 3:
        raise ValueError("Trajectory LOO requires at least three training samples.")
    loo_mse = np.full(n_train, np.inf)
    for i in range(n_train):
        keep = np.arange(n_train) != i
        remaining_inputs = samples_train[keep]
        remaining_coefficients = coefficients[:, keep]
        mean = remaining_inputs.mean(axis=0)
        std = remaining_inputs.std(axis=0)
        std[std == 0] = 1.0
        scaled = (remaining_inputs - mean) / std
        # OLS is independent per trajectory, so remaining coefficient columns
        # are unchanged when one trajectory is removed.
        with redirect_stdout(StringIO()):
            fold_models = kriging.optimize_gp_hyperparameters(
                scaled, remaining_coefficients, remaining_coefficients.mean(axis=1))
        predicted_coefficients = kriging.predict_narx_coefficients(
            samples_train[i], fold_models, scaled, mean, std)[0]
        prediction = narx.recursive_narx(
            y_train[:narx.MAX_LAG, i], u_train[:, i], terms, predicted_coefficients)
        if prediction is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                mse = float(np.mean((prediction - y_train[:, i]) ** 2))
            if np.isfinite(mse):
                loo_mse[i] = mse
        print(f"Trajectory LOO {i + 1}/{n_train}: MSE={loo_mse[i]:.6e} m^2", flush=True)
    return loo_mse


@threadpool_limits.wrap(limits=1, user_api="blas")
def calculate_candidate_variances(candidate_inputs, models, training_scaled,
                                  input_mean, input_std):
    """Latent GP posterior variances, shaped (candidates, NARX coefficients)."""
    variances = np.empty((len(candidate_inputs), len(models)))
    for start in range(0, len(candidate_inputs), PREDICTION_BATCH_SIZE):
        stop = min(start + PREDICTION_BATCH_SIZE, len(candidate_inputs))
        scaled = (candidate_inputs[start:stop] - input_mean) / input_std
        for j, model in enumerate(models):
            cross = kriging.rbf_kernel(
                training_scaled, model["length_scale"], model["signal_variance"],
                other_inputs=scaled)
            solved = solve_triangular(model["cholesky"], cross, lower=True)
            variance = model["signal_variance"] - np.sum(solved ** 2, axis=0)
            tolerance = 1e-7 * model["signal_variance"]
            if not np.isfinite(variance).all() or np.any(variance < -tolerance):
                raise RuntimeError(f"Invalid posterior variance for coefficient {j + 1}.")
            # Clip rounding error only. Jitter belongs to training covariance,
            # and is not added to the latent prediction variance.
            variances[start:stop, j] = np.maximum(variance, 0.0)
    print(f"Candidate coefficient variance shape: {variances.shape}", flush=True)
    return variances


def propagate_output_variance(inputs, time, terms, coefficient_means,
                              coefficient_variances, initial_history):
    """First-order time-averaged output variance for independent coefficient GPs.

    Coefficients remain fixed across time. Initial history is conditioned on
    the provided values, with zero coefficient sensitivity.
    """
    lag = narx.MAX_LAG
    n_inputs, n_terms = coefficient_means.shape
    history = initial_history.astype(float, copy=True)
    sensitivity = np.zeros((lag, n_inputs, n_terms))
    mean_variance = np.zeros(n_inputs)
    failed = np.zeros(n_inputs, dtype=bool)
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(lag, len(time)):
            current = np.zeros(n_inputs)
            current_sensitivity = np.zeros((n_inputs, n_terms))
            for q, (l, m, j, delay) in enumerate(terms):
                input_factor = (inputs[:, 5] * np.sin(inputs[:, 6] * time[k - delay])) ** m
                previous = history[(k - j) % lag]
                phi = previous ** l * input_factor
                current += coefficient_means[:, q] * phi
                current_sensitivity[:, q] += phi
                if l > 0:
                    derivative = coefficient_means[:, q] * l * previous ** (l - 1) * input_factor
                    current_sensitivity += derivative[:, None] * sensitivity[(k - j) % lag]
            variance = np.sum(current_sensitivity ** 2 * coefficient_variances, axis=1)
            mean_variance += variance / len(time)
            failed |= (
                ~np.isfinite(current)
                | ~np.isfinite(current_sensitivity).all(axis=1)
                | ~np.isfinite(mean_variance)
            )
            # Failed candidates stay flagged while other trajectories continue.
            current[failed] = 0.
            current_sensitivity[failed] = 0.
            mean_variance[failed] = 0.
            history[k % lag] = current
            sensitivity[k % lag] = current_sensitivity
    mean_variance[failed] = np.inf
    return mean_variance, failed


@threadpool_limits.wrap(limits=1, user_api="blas")
def calculate_candidate_output_variances(candidate_inputs, time, initial_state, terms,
                                         models, training_scaled, input_mean, input_std,
                                         coefficient_variances):
    mean_variances = np.empty(len(candidate_inputs))
    failed = np.zeros(len(candidate_inputs), dtype=bool)
    rk4_step = load_rk4_step()
    for start in range(0, len(candidate_inputs), PREDICTION_BATCH_SIZE):
        stop = min(start + PREDICTION_BATCH_SIZE, len(candidate_inputs))
        batch = candidate_inputs[start:stop]
        means = kriging.predict_narx_coefficients(
            batch, models, training_scaled, input_mean, input_std)
        initial_history = initial_y2_history(
            batch, time, initial_state, narx.MAX_LAG, rk4_step)
        mean_variances[start:stop], failed[start:stop] = propagate_output_variance(
            batch, time, terms, means, coefficient_variances[start:stop], initial_history)
        print(f"Output variance: {stop:,}/{len(candidate_inputs):,} candidates", flush=True)
    print(f"Nonfinite output-variance propagation: {failed.sum():,} candidates", flush=True)
    return mean_variances, failed


def candidate_joint_pdf(inputs):
    """Physical-coordinate joint density used by the quarter-car generator."""
    standardized = (inputs[:, :5] - NORMAL_MEAN) / NORMAL_STD
    log_pdf = -.5 * np.sum(standardized ** 2, axis=1)
    log_pdf -= np.log(NORMAL_STD * np.sqrt(2 * np.pi)).sum()
    log_pdf -= np.log(AMPLITUDE_BOUNDS[1] - AMPLITUDE_BOUNDS[0])
    log_pdf -= np.log(OMEGA_BOUNDS[1] - OMEGA_BOUNDS[0])
    supported = (
        (inputs[:, 5] >= AMPLITUDE_BOUNDS[0])
        & (inputs[:, 5] <= AMPLITUDE_BOUNDS[1])
        & (inputs[:, 6] >= OMEGA_BOUNDS[0])
        & (inputs[:, 6] <= OMEGA_BOUNDS[1]))
    return np.where(supported, np.exp(log_pdf), 0.)


def calculate_prediction_error_scores(loo_mse, nearest_training_positions,
                                      output_mean_variances, alpha, joint_pdf):
    """Joint density times the weighted LOO MSE and mean output variance."""
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("EPE alpha must be between zero and one.")
    ecv = loo_mse[nearest_training_positions]
    if ecv.shape != output_mean_variances.shape:
        raise ValueError("Each candidate must have one LOO MSE and one output variance.")
    if (np.isnan(ecv).any() or np.isnan(output_mean_variances).any()
            or np.any(ecv < 0) or np.any(output_mean_variances < 0)):
        raise ValueError("LOO MSE and output variance must be nonnegative and not NaN.")
    # Handle the endpoints explicitly so zero times an infinite error is not NaN.
    if alpha == 0:
        scores = output_mean_variances.copy()
    elif alpha == 1:
        scores = ecv.copy()
    else:
        scores = alpha * ecv + (1 - alpha) * output_mean_variances
    if (joint_pdf.shape != scores.shape or not np.isfinite(joint_pdf).all()
            or np.any(joint_pdf < 0)):
        raise ValueError("Each candidate must have a finite nonnegative joint PDF.")
    weighted_scores = np.zeros_like(scores)
    np.multiply(scores, joint_pdf, out=weighted_scores, where=joint_pdf > 0)
    return ecv, weighted_scores


def score_current_model(model):
    samples = model["samples"]
    training_indices = model["training_indices"]
    samples_train = model["samples_train"]
    y_train, u_train = model["y_train"], model["u_train"]
    time, initial_state = model["time"], model["initial_state"]
    terms, a = model["terms"], model["coefficients"]
    models, training_scaled = model["models"], model["scaled_inputs"]
    input_mean, input_std = model["input_mean"], model["input_std"]
    alpha = model.get("epe_alpha", EPE_ALPHA)
    voronoi = assign_voronoi_candidates(
        samples, training_indices, input_mean, input_std)
    print(f"Voronoi assignment: {len(voronoi['candidate_indices']):,} candidates "
          f"assigned to {len(training_indices)} training-point cells.")
    loo_mse = calculate_trajectory_loo(samples_train, y_train, u_train, terms, a)
    candidate_variances = calculate_candidate_variances(
        samples[voronoi["candidate_indices"]], models, training_scaled,
        input_mean, input_std)
    output_variances, variance_failed = calculate_candidate_output_variances(
        samples[voronoi["candidate_indices"]], time, initial_state, terms,
        models, training_scaled, input_mean, input_std, candidate_variances)
    joint_pdf = candidate_joint_pdf(samples[voronoi["candidate_indices"]])
    candidate_ecv, prediction_error_scores = calculate_prediction_error_scores(
        loo_mse, voronoi["nearest_training_positions"], output_variances, alpha,
        joint_pdf)
    print(f"Prediction error scores: {len(prediction_error_scores):,} candidates; "
          f"alpha={alpha:g}; infinite scores="
          f"{np.isinf(prediction_error_scores).sum():,}", flush=True)

    return {
        "training_indices": training_indices.copy(), "loo_mse": loo_mse,
        "candidate_coefficient_variances": candidate_variances,
        "candidate_output_mean_variances": output_variances,
        "candidate_output_variance_failed": variance_failed,
        "candidate_ecv": candidate_ecv, "candidate_joint_pdf": joint_pdf,
        "candidate_prediction_error_scores": prediction_error_scores,
        "epe_alpha": alpha, **voronoi,
    }


def update_epe_alpha(true_mse, ecv_mse, previous_alpha):
    """The errors are already squared/time-averaged; do not square them again."""
    if np.isnan(true_mse) or np.isnan(ecv_mse) or min(true_mse, ecv_mse) < 0:
        raise ValueError("Alpha update requires nonnegative errors, without NaN.")
    if (true_mse == 0 and ecv_mse == 0) or (np.isinf(true_mse) and np.isinf(ecv_mse)):
        print("Alpha error ratio is indeterminate; retaining the previous alpha.", flush=True)
        return previous_alpha
    if ecv_mse == 0 or np.isinf(true_mse):
        return 0.99
    if np.isinf(ecv_mse):
        return 0.0
    # Equivalent to 0.99 * min(0.5 * true_mse / ecv_mse, 1),
    # avoiding overflow when the denominator is very small.
    if true_mse / 2 >= ecv_mse:
        return 0.99
    return 0.99 * (true_mse / 2 / ecv_mse)


@threadpool_limits.wrap(limits=1, user_api="blas")
def enrich_model(model, additions, checkpoint_callback=None):
    """Select the maximum score, acquire its stored response, and refit the GPs."""
    if not isinstance(additions, int) or not 0 <= additions <= len(model["samples"]) - len(model["training_indices"]):
        raise ValueError("N_ADDITIONS must be a nonnegative integer within the unused population.")
    history = []
    for step in range(additions):
        acquisition = score_current_model(model)
        scores = acquisition["candidate_prediction_error_scores"]
        position = int(np.argmax(scores))
        index = int(acquisition["candidate_indices"][position])
        if index in model["training_indices"]:
            raise RuntimeError("Selected a previously used training point.")
        if np.isinf(scores[position]):
            print("Selected an infinite-score candidate; tied maxima use population order.", flush=True)
        # Read only the selected response for fitting after the selection decision.
        with np.load(DATA_PATH, allow_pickle=False) as data:
            new_y = data["y2_all"][:, index]
        new_x = model["samples"][index]
        new_u = new_x[5] * np.sin(new_x[6] * model["time"])
        # Evaluate with the pre-addition GP, before it sees this new response.
        predicted_a = kriging.predict_narx_coefficients(
            new_x, model["models"], model["scaled_inputs"],
            model["input_mean"], model["input_std"])[0]
        prediction = narx.recursive_narx(
            new_y[:narx.MAX_LAG], new_u, model["terms"], predicted_a)
        true_mse = np.inf
        if prediction is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                mse = float(np.mean((prediction - new_y) ** 2))
            if np.isfinite(mse):
                true_mse = mse
        alpha_used = acquisition["epe_alpha"]
        next_alpha = update_epe_alpha(
            true_mse, float(acquisition["candidate_ecv"][position]), alpha_used)
        design = narx.build_narx_matrix(new_y, new_u, model["terms"])
        new_a = narx.fit_ols(design, new_y[narx.MAX_LAG:])
        training_indices = np.r_[model["training_indices"], index]
        samples_train = model["samples"][training_indices]
        coefficients = np.column_stack((model["coefficients"], new_a))
        mean, std = samples_train.mean(axis=0), samples_train.std(axis=0)
        std[std == 0] = 1.
        scaled = (samples_train - mean) / std
        models = kriging.optimize_gp_hyperparameters(
            scaled, coefficients, coefficients.mean(axis=1))
        history.append({
            "added_index": index, "score": float(scores[position]),
            "ecv": float(acquisition["candidate_ecv"][position]),
            "output_mean_variance": float(acquisition["candidate_output_mean_variances"][position]),
            "joint_pdf": float(acquisition["candidate_joint_pdf"][position]),
            "nearest_training_index": int(acquisition["nearest_training_indices"][position]),
            "training_size_before": len(model["training_indices"]),
            "true_mse": true_mse, "alpha_used": alpha_used, "alpha_next": next_alpha,
        })
        model = {
            **model, "training_indices": training_indices, "samples_train": samples_train,
            "y_train": np.column_stack((model["y_train"], new_y)),
            "u_train": np.column_stack((model["u_train"], new_u)),
            "coefficients": coefficients, "models": models, "scaled_inputs": scaled,
            "input_mean": mean, "input_std": std,
            "epe_alpha": next_alpha,
            # Scores describe the model immediately before the latest addition.
            "last_acquisition": acquisition,
        }
        print(f"EPE enrichment {step + 1}/{additions}: added RK4 index={index}, "
              f"score={scores[position]:.6e}; training size={len(training_indices)}; "
              f"alpha={alpha_used:.6g} -> {next_alpha:.6g}", flush=True)
        if checkpoint_callback is not None and (
                (step + 1) % RMSE_CHECKPOINT_INTERVAL == 0 or step + 1 == additions):
            checkpoint_callback({**model, "sampling_history": history.copy()}, step + 1)
    if additions == 0:
        model["last_acquisition"] = score_current_model(model)
    model["sampling_history"] = history
    return model


@threadpool_limits.wrap(limits=1, user_api="blas")
def train_random_enrichment(initial_model, additions, added_indices=None):
    """Add unused random population points to the same initial NARX structure."""
    unused = np.setdiff1d(
        np.arange(len(initial_model["samples"])), initial_model["training_indices"])
    if added_indices is None:
        added = np.random.default_rng(RANDOM_ADDITION_SEED).choice(
            unused, additions, replace=False)
    else:
        added = np.asarray(added_indices, dtype=int)
        if (len(added) != additions or len(np.unique(added)) != additions
                or not np.isin(added, unused).all()):
            raise ValueError("Random additions must be distinct unused population indices.")
    indices = np.r_[initial_model["training_indices"], added]
    inputs = initial_model["samples"][indices]
    with np.load(DATA_PATH, allow_pickle=False) as data:
        extra_y = data["y2_all"][:, added]
    extra_u = initial_model["samples"][added, 5] * np.sin(
        initial_model["time"][:, None] * initial_model["samples"][added, 6])
    a = np.empty((len(initial_model["terms"]), len(indices)))
    a[:, :len(initial_model["training_indices"])] = initial_model["coefficients"]
    for j in range(additions):
        design = narx.build_narx_matrix(extra_y[:, j], extra_u[:, j], initial_model["terms"])
        a[:, len(initial_model["training_indices"]) + j] = narx.fit_ols(
            design, extra_y[narx.MAX_LAG:, j])
    mean, std = inputs.mean(axis=0), inputs.std(axis=0)
    std[std == 0] = 1.
    scaled = (inputs - mean) / std
    print(f"Training random enrichment: {len(indices)} samples", flush=True)
    models = kriging.optimize_gp_hyperparameters(scaled, a, a.mean(axis=1))
    return {
        **initial_model, "training_indices": indices, "samples_train": inputs,
        "y_train": np.column_stack((initial_model["y_train"], extra_y)),
        "u_train": np.column_stack((initial_model["u_train"], extra_u)),
        "coefficients": a, "models": models, "scaled_inputs": scaled,
        "input_mean": mean, "input_std": std, "random_added_indices": added,
    }


@threadpool_limits.wrap(limits=1, user_api="blas")
def compare_initial_and_enriched(initial_model, final_model, random_model, show=True):
    """Compare three models on common finite, held-out stored RK4 inputs."""
    time = initial_model["time"]
    samples = initial_model["samples"]
    models = [initial_model, final_model, random_model]
    labels = [
        f"Initial {len(initial_model['training_indices'])}",
        f"Adaptive {len(final_model['training_indices'])}",
        f"Random {len(initial_model['training_indices'])} + "
        f"{len(random_model['training_indices']) - len(initial_model['training_indices'])}",
    ]
    held_out = np.ones(len(samples), dtype=bool)
    held_out[final_model["training_indices"]] = False
    held_out[random_model["training_indices"]] = False
    common = np.zeros(len(samples), dtype=bool)
    failed_masks = np.zeros((len(models), len(samples)), dtype=bool)
    norms = np.zeros((len(models), len(time)))
    rk4_step = load_rk4_step()
    with np.load(DATA_PATH, allow_pickle=False) as data:
        if not np.array_equal(time, data["time"]):
            raise ValueError("RK4 and model time grids differ.")
        reference = data["y2_all"]
    for start in range(0, len(samples), PREDICTION_BATCH_SIZE):
        stop = min(start + PREDICTION_BATCH_SIZE, len(samples))
        batch = samples[start:stop]
        history = initial_y2_history(
            batch, time, initial_model["initial_state"], narx.MAX_LAG, rk4_step)
        predictions = []
        keep = held_out[start:stop].copy()
        for j, model in enumerate(models):
            coefficients = kriging.predict_narx_coefficients(
                batch, model["models"], model["scaled_inputs"],
                model["input_mean"], model["input_std"])
            prediction, failed = recursive_batch(
                batch, time, history, model["terms"], coefficients, narx.MAX_LAG)
            failed_masks[j, start:stop] = failed
            keep &= ~failed
            predictions.append(prediction)
        actual = reference[:, start:stop]
        keep &= np.isfinite(actual).all(axis=0)
        common[start:stop] = keep
        for j, prediction in enumerate(predictions):
            # Stable squared-error aggregation across paired trajectories.
            with np.errstate(over="ignore", invalid="ignore"):
                difference = prediction[:, keep] - actual[:, keep]
                contribution = np.hypot.reduce(np.abs(difference), axis=1)
            norms[j] = np.hypot(norms[j], contribution)
        print(f"RMSE comparison: {stop:,}/{len(samples):,} inputs", flush=True)
    if not common.any():
        raise RuntimeError("No common finite held-out trajectory remains for RMSE.")
    rmse = norms / np.sqrt(common.sum())
    failed_counts = np.count_nonzero(failed_masks & held_out[None, :], axis=1)
    print(f"Common finite held-out trajectories: {common.sum():,}/{held_out.sum():,}")
    for label, count in zip(labels, failed_counts):
        print(f"{label}: nonfinite held-out trajectories={count:,}")
    initial_size = len(initial_model["training_indices"])
    added_count = len(final_model["training_indices"]) - initial_size
    output_dir = OUTPUT_DIR / f"seed_{SEED}_initial_{initial_size}_added_{added_count}"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / "rmse_statistics.npz", time=time, rmse=rmse, labels=labels,
        common_finite_mask=common, held_out_mask=held_out, failed_masks=failed_masks,
        initial_training_indices=initial_model["training_indices"],
        final_training_indices=final_model["training_indices"],
        random_training_indices=random_model["training_indices"],
        random_addition_seed=RANDOM_ADDITION_SEED,
        initial_epe_alpha=EPE_ALPHA, final_epe_alpha=final_model["epe_alpha"],
        alpha_used=[entry["alpha_used"] for entry in final_model["sampling_history"]],
        alpha_next=[entry["alpha_next"] for entry in final_model["sampling_history"]],
        true_mse=[entry["true_mse"] for entry in final_model["sampling_history"]],
        ecv_mse=[entry["ecv"] for entry in final_model["sampling_history"]],
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    for label, curve, style in zip(labels, rmse, (":", "-", "--")):
        ax.plot(time, curve, linestyle=style, label=label)
    ax.set(xlabel="Time (s)", ylabel="Displacement y2 RMSE (m)",
           title=f"Common finite held-out trajectories: {common.sum():,}/{held_out.sum():,}")
    ax.grid(alpha=.3)
    ax.legend()
    fig.text(.5, .01, "Nonfinite held-out: " + "; ".join(
        f"{label}: {count}" for label, count in zip(labels, failed_counts)),
        ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(output_dir / "time_rmse.png", dpi=180)
    if show:
        plt.show()
    return {"time": time, "rmse": rmse, "labels": labels,
            "common_finite_mask": common, "failed_counts": failed_counts}


@threadpool_limits.wrap(limits=1, user_api="blas")
def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"RK4 reference data not found: {DATA_PATH}")
    with np.load(DATA_PATH, allow_pickle=False) as data:
        time = data["time"]
        samples = data["samples"]
        if len(samples) < N_POPULATION:
            raise ValueError(f"At least {N_POPULATION:,} stored samples are required.")
        if not 1 < N_TRAIN <= N_POPULATION:
            raise ValueError("Require 1 < N_TRAIN <= N_POPULATION.")
        samples = samples[:N_POPULATION]
        training_indices = np.random.default_rng(SEED).choice(
            N_POPULATION, size=N_TRAIN, replace=False)
        samples_train = samples[training_indices]
        y_train = data["y2_all"][:, training_indices]
        initial_state = data["initial_state"]
    u_train = samples_train[:, 5] * np.sin(time[:, None] * samples_train[:, 6])
    print(f"Loaded population: {len(samples):,}; training samples: {N_TRAIN}")

    # Same LARS-path representative candidates and final OLS/recursive selection
    # as NARX_LARS.py. Only training responses enter structure selection.
    all_terms = narx.make_narx_terms()
    print("Selecting the sparse NARX structure...", flush=True)
    candidates, sample_results, selected_positions = narx.generate_structure_candidates(
        y_train, u_train, training_indices, all_terms)
    best, evaluations = narx.select_narx_model(
        y_train, u_train, all_terms, candidates)
    terms = all_terms[best["term_indices"]]
    a = best["coefficients"]  # (selected terms, training samples), fitted by OLS.
    print(f"Selected NARX: {len(terms)} terms; mean relative error={best['mean_relative_error']:.6e}")
    narx.print_selected_terms(terms)

    # Independent RBF GP for each coefficient, with the quarter-car optimizer.
    input_mean = samples_train.mean(axis=0)
    input_std = samples_train.std(axis=0)
    input_std[input_std == 0] = 1.0
    training_scaled = (samples_train - input_mean) / input_std
    print("Training coefficient Kriging models...", flush=True)
    models = kriging.optimize_gp_hyperparameters(training_scaled, a, a.mean(axis=1))
    print(f"Kriging-NARX training completed with {N_TRAIN} samples.")
    model = {
        "time": time, "initial_state": initial_state, "samples": samples,
        "training_indices": training_indices, "samples_train": samples_train,
        "y_train": y_train, "u_train": u_train, "terms": terms, "coefficients": a,
        "models": models, "scaled_inputs": training_scaled,
        "input_mean": input_mean, "input_std": input_std,
        "selected_positions": selected_positions, "sample_results": sample_results,
        "candidate_evaluations": evaluations,
        "epe_alpha": EPE_ALPHA,
    }
    initial_model = model.copy()
    if RMSE_CHECKPOINT_INTERVAL <= 0:
        raise ValueError("RMSE_CHECKPOINT_INTERVAL must be positive.")
    unused = np.setdiff1d(np.arange(len(samples)), training_indices)
    random_order = np.random.default_rng(RANDOM_ADDITION_SEED).choice(
        unused, N_ADDITIONS, replace=False)
    comparisons = []
    random_model = None

    def evaluate_checkpoint(adaptive_model, added_count):
        nonlocal random_model
        random_model = train_random_enrichment(
            initial_model, added_count, added_indices=random_order[:added_count])
        print(f"Evaluating 100,000 inputs after {added_count} additions...", flush=True)
        comparison = compare_initial_and_enriched(
            initial_model, adaptive_model, random_model, show=False)
        comparisons.append({"added_count": added_count, **comparison})

    final_model = enrich_model(model, N_ADDITIONS, checkpoint_callback=evaluate_checkpoint)
    final_model["initial_model"] = initial_model
    final_model["random_model"] = random_model
    final_model["comparisons"] = comparisons
    if comparisons:
        final_model["comparison"] = comparisons[-1]
    plt.show()
    return final_model



if __name__ == "__main__":
    result = main()
