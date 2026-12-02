"""Compare LHS/random 100 and two adaptive enrichments of a shared LHS 50.

Stored RK4 responses are accessed for fitting only after an input is selected.
Acquisition uses GP variance and recursive sensitivities on initial training inputs.
"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtri
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

import Kriging as kriging
import NARX_LARS as narx
from compare_six_models import calculate_time_rmse
from quarter_car_prediction import initial_y2_history, load_rk4_step, run_population_prediction


N_INITIAL = 50
N_FINAL = 100
CANDIDATE_POOL_SIZE = 10000
N_PREDICT = 100000
SEEDS = range(11, 16)
BATCH_SIZE = 2000
OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "kriging_structure_adaptive_comparison"
NORMAL_MEAN = np.array([2000.0, 2000.0, 20.0, 40.0, 600.0])
NORMAL_STD = np.array([200.0, 200.0, 2.0, 4.0, 60.0])
AMPLITUDE_BOUNDS = (0.09, 0.11)
OMEGA_BOUNDS = (1.8 * np.pi, 2.2 * np.pi)
PDF_EXPONENT = 0.5
SENSITIVITY_UPDATE_INTERVAL = 10
SENSITIVITY_START_TIME = 5.0
STRUCTURE_UPDATE_INTERVAL = 10


def fit_one_trajectory(index, inputs, responses, time, terms):
    y = responses[:, index]
    u = inputs[index, 5] * np.sin(inputs[index, 6] * time)
    design = narx.build_narx_matrix(y, u, terms)
    return narx.fit_ols(design, y[narx.MAX_LAG:])


@threadpool_limits.wrap(limits=1, user_api="blas")
def fit_gp(inputs, a, input_mean, input_std):
    scaled = (inputs - input_mean) / input_std
    # Keep one progress line per enrichment step; optimizer warnings remain visible.
    with redirect_stdout(StringIO()):
        models = kriging.optimize_gp_hyperparameters(scaled, a, a.mean(axis=1))
    return {"models": models, "scaled_inputs": scaled,
            "input_mean": input_mean, "input_std": input_std}


def predict_coefficients(fitted, inputs):
    return kriging.predict_narx_coefficients(
        inputs, fitted["models"], fitted["scaled_inputs"],
        fitted["input_mean"], fitted["input_std"]
    )


def recursive_sensitivity_weights(inputs, time, terms, coefficients, initial_history):
    """Average squared total derivatives over times at or after the configured start."""
    n_terms = len(terms)
    n_inputs = len(inputs)
    lag = narx.MAX_LAG
    prediction = np.zeros((len(time), n_inputs))
    prediction[:lag] = initial_history
    sensitivity = np.zeros((len(time), n_inputs, n_terms))
    with np.errstate(over="ignore", invalid="ignore"):
        for n in range(lag, len(time)):
            for q, (l, m, j, k) in enumerate(terms):
                road = inputs[:, 5] * np.sin(inputs[:, 6] * time[n - k])
                input_factor = road ** m
                phi = prediction[n - j] ** l * input_factor
                prediction[n] += coefficients[:, q] * phi
                # Direct coefficient derivative.
                sensitivity[n, :, q] += phi
                if l > 0:
                    # Chain rule through earlier predictions, including all coefficients.
                    derivative = coefficients[:, q] * l * prediction[n - j] ** (l - 1) * input_factor
                    sensitivity[n] += derivative[:, None] * sensitivity[n - j]
    if not np.isfinite(prediction).all() or not np.isfinite(sensitivity).all():
        raise RuntimeError("Representative trajectories or recursive sensitivities diverged.")
    selected_times = np.asarray(time)[lag:] >= SENSITIVITY_START_TIME
    if not np.any(selected_times):
        raise ValueError("Sensitivity start time leaves no prediction times to average.")
    late_sensitivity = sensitivity[lag:][selected_times]
    # A common scaling preserves relative mean-square weights and prevents overflow.
    scale = np.max(np.abs(late_sensitivity))
    if scale == 0.0:
        raise RuntimeError("All recursive sensitivities are zero.")
    weights = np.mean((late_sensitivity / scale) ** 2, axis=(0, 1))
    return weights / weights.max()


@threadpool_limits.wrap(limits=1, user_api="blas")
def acquisition_scores(fitted, candidate_inputs, sensitivity_weights,
                       pdf_exponent=PDF_EXPONENT, variance_exponent=1.0, weight_exponent=1.0):
    """Joint PDF**0.5 times sensitivity-weighted coefficient posterior variances."""
    scores = np.zeros(len(candidate_inputs))
    for start in range(0, len(candidate_inputs), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(candidate_inputs))
        scaled = (candidate_inputs[start:stop] - fitted["input_mean"]) / fitted["input_std"]
        for j, model in enumerate(fitted["models"]):
            weight = sensitivity_weights[j] ** weight_exponent
            if weight == 0.0:
                continue
            k_star = kriging.rbf_kernel(
                fitted["scaled_inputs"], model["length_scale"],
                model["signal_variance"], other_inputs=scaled
            )
            v = solve_triangular(model["cholesky"], k_star, lower=True)
            variance = model["signal_variance"] - np.sum(v ** 2, axis=0)
            tolerance = 1e-7 * model["signal_variance"]
            if np.any(variance < -tolerance):
                raise RuntimeError("Negative GP posterior variance exceeds rounding tolerance.")
            scores[start:stop] += weight * np.maximum(variance, 0.0) ** variance_exponent
    if not np.isfinite(scores).all():
        raise RuntimeError("Acquisition scores contain nonfinite values.")

    # Independent input model used to generate the quarter-car population.
    standardized = (candidate_inputs[:, :5] - NORMAL_MEAN) / NORMAL_STD
    log_joint_pdf = -0.5 * np.sum(standardized ** 2, axis=1)
    log_joint_pdf -= np.sum(np.log(NORMAL_STD * np.sqrt(2.0 * np.pi)))
    in_uniform_support = (
        (candidate_inputs[:, 5] >= AMPLITUDE_BOUNDS[0])
        & (candidate_inputs[:, 5] <= AMPLITUDE_BOUNDS[1])
        & (candidate_inputs[:, 6] >= OMEGA_BOUNDS[0])
        & (candidate_inputs[:, 6] <= OMEGA_BOUNDS[1])
    )
    log_joint_pdf += -np.log(AMPLITUDE_BOUNDS[1] - AMPLITUDE_BOUNDS[0])
    log_joint_pdf += -np.log(OMEGA_BOUNDS[1] - OMEGA_BOUNDS[0])
    log_joint_pdf[~in_uniform_support] = -np.inf

    # Subtracting the maximum preserves candidate ranking and avoids underflow.
    pdf_weight = np.zeros(len(log_joint_pdf))
    pdf_weight[in_uniform_support] = np.exp(
        pdf_exponent * (log_joint_pdf[in_uniform_support] - np.max(log_joint_pdf)))
    weighted_scores = scores * pdf_weight
    if not np.isfinite(weighted_scores).all() or np.max(weighted_scores) <= 0.0:
        raise RuntimeError("PDF-weighted acquisition scores are invalid.")
    return weighted_scores, scores, pdf_weight


def evaluate_seed(results, reference, all_inputs, training_union, initial_seed, output_dir):
    first = results[0]["population"]
    time, indices = first["time"], first["reference_indices"]
    held_out = ~np.isin(indices, training_union)
    common = held_out.copy()
    for start in range(0, len(indices), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(indices))
        values = reference[:, indices[start:stop]]
        common[start:stop] &= np.isfinite(values).all(axis=0)
    for result in results:
        population = result["population"]
        if (not np.array_equal(indices, population["reference_indices"])
                or not np.array_equal(population["samples"], all_inputs[indices])
                or not np.array_equal(time, population["time"])):
            raise ValueError("Models must use identical paired RK4 inputs and time grids.")
        result["finite"] = ~population["failed"].copy()
        common &= result["finite"]
    if common.sum() < 2:
        raise RuntimeError("Too few common finite held-out trajectories to compare RMSE.")

    counts = "; ".join(
        f"{r['label']}: {np.count_nonzero(held_out & ~r['finite']):,}"
        for r in results
    )
    print(f"Seed {initial_seed}: common finite held-out {common.sum():,}/{held_out.sum():,}. "
          f"Excluded nonfinite: {counts}", flush=True)
    for result in results:
        result["rmse"] = calculate_time_rmse(
            result["population"]["prediction"], reference, indices, common
        )
        print(f"{result['label']}: nonfinite trajectories "
              f"{np.count_nonzero(~result['finite']):,}/{len(indices):,}", flush=True)
        if not np.isfinite(result["rmse"]).all():
            print(f"{result['label']}: RMSE exceeds numerical range at some times.")
    labels = [r["label"] for r in results]
    rmse = np.stack([r["rmse"] for r in results])
    np.savez(output_dir / "comparison_statistics.npz", time=time, initial_seed=initial_seed,
             labels=labels, reference_indices=indices,
             common_finite_mask=common, held_out_mask=held_out,
             model_finite=np.stack([r["finite"] for r in results]),
             time_rmse=rmse)
    return labels, rmse


def lhs_inputs(count, rng):
    unit = qmc.LatinHypercube(d=7, seed=rng).random(count)
    physical = NORMAL_MEAN + NORMAL_STD * ndtri(unit[:, :5])
    forcing = qmc.scale(unit[:, 5:], [AMPLITUDE_BOUNDS[0], OMEGA_BOUNDS[0]],
                        [AMPLITUDE_BOUNDS[1], OMEGA_BOUNDS[1]])
    return np.column_stack((physical, forcing))


def train_baseline(x_train, y_train, time, indices, previous_terms=None,
                   input_mean=None, input_std=None):
    u_train = x_train[:, 5] * np.sin(time[:, None] * x_train[:, 6])
    all_terms = narx.make_narx_terms()
    print(f"Selecting NARX structure with {len(indices)} samples...", flush=True)
    candidates, _, _ = narx.generate_structure_candidates(y_train, u_train, indices, all_terms)
    if previous_terms is not None:
        lookup = {tuple(term): i for i, term in enumerate(all_terms)}
        previous_columns = np.array(sorted(lookup[tuple(term)] for term in previous_terms))
        if not any(np.array_equal(previous_columns, np.sort(c)) for c in candidates):
            candidates.append(previous_columns)
    best, _ = narx.select_narx_model(y_train, u_train, all_terms, candidates)
    terms = all_terms[best["term_indices"]]
    narx.print_selected_terms(terms)
    a = kriging.fit_coefficient_matrix(
        {"best_terms": terms, "y_train": y_train, "u_train": u_train}, "lars"
    )
    mean = x_train.mean(axis=0) if input_mean is None else input_mean.copy()
    std = x_train.std(axis=0) if input_std is None else input_std.copy()
    std[std == 0] = 1.0
    scaled = (x_train - mean) / std
    models = kriging.optimize_gp_hyperparameters(scaled, a, a.mean(axis=1))
    return terms, a, {"models": models, "scaled_inputs": scaled,
                      "input_mean": mean, "input_std": std}


def enrich_adaptively(initial_inputs, initial_y, initial_terms, initial_a, initial_gp,
                      candidate_pool, inputs, responses, time, update_structure,
                      output_dir, initial_seed):
    """Select responses sequentially; refit structure only at configured updates."""
    terms = initial_terms.copy()
    coefficients = initial_a.copy()
    fitted = initial_gp
    input_mean, input_std = fitted["input_mean"], fitted["input_std"]
    pool = candidate_pool.copy()
    added, scores_history = [], []
    variance_history, pdf_history = [], []
    all_terms = narx.make_narx_terms()
    lookup = {tuple(term): i for i, term in enumerate(all_terms)}
    weights_history, active_history, update_sizes = [], [], []
    acquisition_history = []
    mode = "structure_update" if update_structure else "fixed_structure"
    output_dir.mkdir(parents=True, exist_ok=True)
    initial_history = initial_y[:narx.MAX_LAG]

    def refresh_weights():
        return recursive_sensitivity_weights(
            initial_inputs, time, terms, predict_coefficients(fitted, initial_inputs),
            initial_history)

    def align(values):
        result = np.zeros(len(all_terms))
        for term, value in zip(terms, values):
            result[lookup[tuple(term)]] = value
        return result

    weights = refresh_weights()
    weights_history.append(align(weights))
    active_history.append(align(np.ones(len(terms))).astype(bool))
    update_sizes.append(N_INITIAL)
    for size in range(N_INITIAL, N_FINAL):
        scores, variance, pdf = acquisition_scores(fitted, inputs[pool], weights)
        acquisition_history.append(align(weights))
        position = int(np.argmax(scores))
        selected = int(pool[position])
        added.append(selected)
        scores_history.append(float(scores[position]))
        variance_history.append(float(variance[position]))
        pdf_history.append(float(pdf[position]))
        pool = np.delete(pool, position)
        training_inputs = np.vstack((initial_inputs, inputs[added]))
        structure_due = update_structure and (
            (size + 1 - N_INITIAL) % STRUCTURE_UPDATE_INTERVAL == 0
            or size + 1 == N_FINAL)
        if structure_due:
            # Only acquired responses enter structure selection and OLS fitting.
            training_y = np.column_stack((initial_y, responses[:, added]))
            terms, coefficients, fitted = train_baseline(
                training_inputs, training_y, time, np.arange(size + 1),
                previous_terms=terms, input_mean=input_mean, input_std=input_std)
            print(f"Structure refreshed at N={size + 1}: {len(terms)} terms", flush=True)
        else:
            new_a = fit_one_trajectory(selected, inputs, responses, time, terms)
            coefficients = np.column_stack((coefficients, new_a))
            fitted = fit_gp(training_inputs, coefficients, input_mean, input_std)
        if structure_due or (size + 1 - N_INITIAL) % SENSITIVITY_UPDATE_INTERVAL == 0:
            weights = refresh_weights()
            weights_history.append(align(weights))
            active_history.append(align(np.ones(len(terms))).astype(bool))
            update_sizes.append(size + 1)
        print(f"{mode} {size + 1}/{N_FINAL}: RK4 index={selected}, "
              f"score={scores[position]:.6e}, terms={len(terms)}", flush=True)
        np.savez(
            output_dir / "sampling_history.npz", initial_lhs_inputs=initial_inputs,
            candidate_indices=candidate_pool, added_indices=np.array(added),
            adaptive_inputs=training_inputs, scores=scores_history,
            variance_scores=variance_history, pdf_weights=pdf_history,
            all_terms=all_terms, final_terms=terms, coefficients=coefficients,
            sensitivity_weights=np.array(weights_history),
            active_terms_at_update=np.array(active_history),
            acquisition_weights=np.array(acquisition_history), update_sizes=update_sizes,
            initial_seed=initial_seed, pdf_exponent=PDF_EXPONENT,
            sensitivity_start_time=SENSITIVITY_START_TIME,
            sensitivity_update_interval=SENSITIVITY_UPDATE_INTERVAL,
            structure_update_interval=STRUCTURE_UPDATE_INTERVAL,
            structure_updates_enabled=update_structure)
    return terms, fitted, np.array(added, dtype=int)


def run_seed(initial_seed, inputs, responses, time, initial_state):
    if not 1 < N_INITIAL < N_FINAL:
        raise ValueError("Require 1 < N_INITIAL < N_FINAL.")
    output_dir = OUTPUT_DIR / f"seed_{initial_seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    if max(N_PREDICT, CANDIDATE_POOL_SIZE, N_FINAL) > len(inputs):
        raise ValueError("Not enough stored RK4 samples.")
    if CANDIDATE_POOL_SIZE < N_FINAL - N_INITIAL:
        raise ValueError("Candidate pool is too small to reach N_FINAL.")
    initial_rng, lhs_rng, pool_rng, random_rng = [
        np.random.default_rng(stream)
        for stream in np.random.SeedSequence(initial_seed).spawn(4)
    ]
    candidate_pool = pool_rng.choice(len(inputs), CANDIDATE_POOL_SIZE, replace=False)
    random_indices = random_rng.choice(len(inputs), N_FINAL, replace=False)
    initial_inputs = lhs_inputs(N_INITIAL, initial_rng)
    lhs100 = lhs_inputs(N_FINAL, lhs_rng)
    rk4_y = initial_y2_history(
        np.vstack((initial_inputs, lhs100)), time, initial_state,
        len(time), load_rk4_step())
    initial_y = rk4_y[:, :N_INITIAL]
    terms, a_initial, initial_gp = train_baseline(
        initial_inputs, initial_y, time, np.arange(N_INITIAL))
    lhs_terms, a_lhs, lhs_gp = train_baseline(
        lhs100, rk4_y[:, N_INITIAL:], time, np.arange(N_FINAL))
    random_terms, a_random, random_gp = train_baseline(
        inputs[random_indices], responses[:, random_indices], time, random_indices)
    fixed_terms, fixed_gp, fixed_added = enrich_adaptively(
        initial_inputs, initial_y, terms, a_initial, initial_gp, candidate_pool,
        inputs, responses, time, False, output_dir / "adaptive_fixed", initial_seed)
    updated_terms, updated_gp, updated_added = enrich_adaptively(
        initial_inputs, initial_y, terms, a_initial, initial_gp, candidate_pool,
        inputs, responses, time, True, output_dir / "adaptive_structure", initial_seed)
    np.savez(output_dir / "designs.npz", initial_lhs_inputs=initial_inputs,
             lhs_inputs=lhs100, random_indices=random_indices,
             candidate_indices=candidate_pool, fixed_added_indices=fixed_added,
             updated_added_indices=updated_added, lhs_terms=lhs_terms,
             random_terms=random_terms, initial_terms=terms,
             fixed_terms=fixed_terms, updated_terms=updated_terms,
             a_lhs=a_lhs, a_random=a_random, seed=initial_seed)
    results = []
    for key, label, fitted, training, model_terms in (
        ("lhs", f"LHS {N_FINAL}", lhs_gp, np.empty(0, dtype=int), lhs_terms),
        ("random", f"Random {N_FINAL}", random_gp, random_indices, random_terms),
        ("adaptive_fixed", f"LHS {N_INITIAL} + adaptive (fixed structure)",
         fixed_gp, fixed_added, fixed_terms),
        ("adaptive_structure", f"LHS {N_INITIAL} + adaptive (updated structure)",
         updated_gp, updated_added, updated_terms),
    ):
        population = run_population_prediction(
            time=time, initial_state=initial_state, terms=model_terms,
            predict_coefficients=lambda x, fitted=fitted: predict_coefficients(fitted, x),
            n_samples=N_PREDICT, seed=initial_seed, batch_size=BATCH_SIZE,
            max_lag=narx.MAX_LAG, output_dir=output_dir / key,
            model_name=label, training_indices=training, reference_path=narx.DATA_PATH)
        results.append({"label": label, "population": population})
    training_union = np.unique(np.concatenate((random_indices, fixed_added, updated_added)))
    return evaluate_seed(results, responses, inputs, training_union, initial_seed, output_dir)


def main():
    with np.load(narx.DATA_PATH, allow_pickle=False) as data:
        inputs, responses = data["samples"], data["y2_all"]
        time, initial_state = data["time"], data["initial_state"]
    seed_errors = []
    for seed in SEEDS:
        print(f"Running comparison with seed {seed}", flush=True)
        labels, rmse = run_seed(seed, inputs, responses, time, initial_state)
        seed_errors.append(rmse)

    np.savez(OUTPUT_DIR / "all_seed_rmse.npz", time=time, seeds=list(SEEDS),
             labels=labels, seed_rmse=np.array(seed_errors))
    # Each seed contributes one RMSE curve per model with equal weight.
    mean_rmse = np.mean(seed_errors, axis=0)
    fig, ax = plt.subplots(figsize=(11, 6))
    for label, curve, style in zip(labels, mean_rmse, (":", "--", "-.", "-")):
        ax.plot(time, curve, linestyle=style, label=label)
    ax.set(title=f"Mean y2 RMSE against RK4 across {len(SEEDS)} seeds",
           xlabel="Time (s)", ylabel="Mean RMSE (m)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mean_time_rmse.png", dpi=180)
    fig.savefig(OUTPUT_DIR / "mean_time_rmse.pdf")
    plt.show()


if __name__ == "__main__":
    main()
