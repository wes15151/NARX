# %%
from time import perf_counter
script_started = perf_counter()
from pathlib import Path
import numpy as np
from generate_quarter_car_data import simulate_quarter_car

data_path = Path(__file__).resolve().parent / "quarter_car_data.npz"
if not data_path.exists():
    raise FileNotFoundError("Run generate_quarter_car_data.py first to create quarter_car_data.npz")
with np.load(data_path, allow_pickle=False) as data:
    time = data["time"]
    samples = data["samples"]
    y2_all = data["y2_all"]
    train_indices = data["train_indices"]
    dt = float(data["dt"])
    initial_state = data["initial_state"]
    rk4_reference_seconds = float(data["rk4_seconds"]) if "rk4_seconds" in data else None
n_samples = samples.shape[0]
n_steps = len(time) - 1
t_end = float(time[-1])

from itertools import combinations
from sklearn.linear_model import lars_path
from UQpy.distributions import Normal, Uniform, JointIndependent
from UQpy.surrogates.polynomial_chaos.polynomials.baseclass.PolynomialBasis import PolynomialBasis
from UQpy.surrogates.polynomial_chaos.regressions import LeastAngleRegression, LeastSquareRegression
from UQpy.surrogates.polynomial_chaos.PolynomialChaosExpansion import PolynomialChaosExpansion
from threadpoolctl import threadpool_limits

TRAINING_SEED = 42
training_sizes = (50,)
if n_samples <= max(training_sizes):
    raise ValueError("The stored population must exceed the training size.")
training_pool_indices = np.random.default_rng(TRAINING_SEED).choice(
    n_samples, size=max(training_sizes), replace=False
)
common_validation_indices = np.setdiff1d(np.arange(n_samples), training_pool_indices)

# %%
NARX_term = []
for l in range(4):
    for m in range(2):
        if l + m > 3:
            continue
        y_lags = range(1, 5) if l > 0 else [0]
        u_lags = range(5) if m > 0 else [0]
        for j in y_lags:
            for k in u_lags:
                NARX_term.append((l, m, j, k))
NARX_term = np.array(NARX_term, dtype=int)



def build_narx_matrix(y, u, NARX_term):
    max_lag = int(np.max(NARX_term[:, 2:4]))
    indices = np.arange(max_lag, len(y))
    Phi = np.ones((len(indices), len(NARX_term)))
    for q, (l, m, j, k) in enumerate(NARX_term):
        Phi[:, q] = y[indices - j] ** l * u[indices - k] ** m
    return Phi


def recursive_narx(y_initial, u, terms, beta, max_lag):
    prediction = np.zeros(len(u))
    prediction[:max_lag] = y_initial[:max_lag]
    l, m, j, k = terms.T
    with np.errstate(over="ignore", invalid="ignore"):
        for n in range(max_lag, len(u)):
            values = prediction[n - j] ** l * u[n - k] ** m
            prediction[n] = values @ beta
            if not np.isfinite(prediction[n]):
                return None
    return prediction


@threadpool_limits.wrap(limits=1, user_api="blas")
def fit_sparse_pce_degree(basis, target, inputs):
    n = len(target)
    centered = basis - basis.mean(axis=0)
    scales = np.linalg.norm(centered, axis=0)
    usable = np.flatnonzero(scales > 1e-12)
    supports = [np.array([0], dtype=int)]
    if len(usable) > 0 and np.var(target) > 0:
        regression = LeastAngleRegression(
            fit_intercept=False, n_nonzero_coefs=min(n - 2, len(usable))
        )
        regression.run(inputs, target - target.mean(), centered[:, usable] / scales[usable])
        seen = {(0,)}
        for coefficients in regression.Beta_path.T:
            tolerance = 1e-10 * np.max(np.abs(coefficients))
            active = usable[np.abs(coefficients) > tolerance]
            key = tuple(sorted([0, *active.tolist()]))
            if key not in seen and len(key) < n:
                seen.add(key)
                supports.append(np.array(key, dtype=int))

    best = None
    variance_sum = np.sum((target - target.mean()) ** 2)
    for support in supports:
        design = basis[:, support]
        column_scales = np.linalg.norm(design, axis=0)
        column_scales[column_scales == 0] = 1.0
        scaled = design / column_scales
        left, singular, right = np.linalg.svd(scaled, full_matrices=False)
        cutoff = np.finfo(float).eps * max(scaled.shape) * singular[0]
        if np.count_nonzero(singular > cutoff) != len(support):
            continue
        beta = (right.T @ ((left.T @ target) / singular)) / column_scales
        leverage = np.sum(left ** 2, axis=1)
        if np.any(1 - leverage <= 1e-10):
            continue
        residual = target - design @ beta
        if variance_sum == 0:
            loo = 0.0
        else:
            loo = np.sum((residual / (1 - leverage)) ** 2) / variance_sum
        if np.isfinite(loo) and (best is None or loo < best["loo_error"]):
            best = {"support": support, "coefficients": beta, "loo_error": float(loo)}
    if best is None:
        raise ValueError("No numerically valid sparse PCE fit was found.")
    return best


def train_adaptive_pce(basis, targets, inputs):
    started = perf_counter()
    models, results = [], []
    coefficients = np.zeros((len(PCE_multi_index), targets.shape[1]))
    for coefficient_id in range(targets.shape[1]):
        target = targets[:, coefficient_id]
        best_result = None
        degree_history = []
        for degree in range(1, p_max + 1):
            columns = np.flatnonzero(total_degrees <= degree)
            result = fit_sparse_pce_degree(basis[:, columns], target, inputs)
            result["term_indices"] = columns[result["support"]]
            result["search_degree"] = degree
            degree_history.append({
                "degree": degree, "loo_error": result["loo_error"],
                "n_terms": len(result["support"]),
            })
            if best_result is None or result["loo_error"] < best_result["loo_error"]:
                best_result = result
        best_result["degree_history"] = degree_history
        indices = best_result["term_indices"]
        sparse_basis = PolynomialBasis(
            inputs_number=n_variables,
            polynomials_number=len(indices),
            multi_index_set=PCE_multi_index[indices],
            polynomials=[polynomials[index] for index in indices],
            distributions=input_distribution,
        )
        model = PolynomialChaosExpansion(sparse_basis, LeastSquareRegression())
        model.set_data(inputs, target)
        model.coefficients = best_result["coefficients"].reshape(-1, 1)
        model.outputs_number = 1
        models.append(model)
        results.append(best_result)
        coefficients[indices, coefficient_id] = best_result["coefficients"]
    return {"models": models, "results": results, "coefficients": coefficients,
            "training_seconds": perf_counter() - started}


def predict_pce_narx_population(samples, time, initial_history, terms, coefficients):
    n_times, n_population = len(time), len(samples)
    lag = int(np.max(terms[:, 2:4]))
    prediction = np.full((n_times, n_population), np.nan)
    prediction[:lag] = initial_history[:lag]
    failed = np.zeros(n_population, dtype=bool)
    with np.errstate(over="ignore", invalid="ignore"):
        for n in range(lag, n_times):
            next_response = np.zeros(n_population)
            for q, (l, m, j, k) in enumerate(terms):
                value = np.ones(n_population)
                if l > 0:
                    value *= prediction[n - j] ** l
                if m > 0:
                    road = samples[:, 5] * np.sin(samples[:, 6] * time[n - k])
                    value *= road ** m
                next_response += coefficients[:, q] * value
            failed |= ~np.isfinite(next_response)
            next_response[failed] = np.nan
            prediction[n] = next_response
    return prediction, failed



def select_narx_model(train_indices, training_samples=None, training_responses=None,
                      large_response_threshold=1.2, response_name="x1"):
    training_started = perf_counter()
    n_train = len(train_indices)

    samples_train = samples[train_indices, :] if training_samples is None else training_samples
    y_train = y2_all[:, train_indices] if training_responses is None else training_responses
    u_train = samples_train[:, 5] * np.sin(time[:, None] * samples_train[:, 6])

    peak_train = np.max(np.abs(y_train), axis=0)
    large_response_mask = peak_train >= large_response_threshold
    selected_indices = train_indices[large_response_mask]
    samples_selected = samples_train[large_response_mask, :]
    y_selected = y_train[:, large_response_mask]
    u_selected = u_train[:, large_response_mask]
    n_selected = np.count_nonzero(large_response_mask)

    Phi_selected = np.empty((len(time) - 4, len(NARX_term), n_selected))
    for i in range(n_selected):
        Phi_selected[:, :, i] = build_narx_matrix(
            y_selected[:, i], u_selected[:, i], NARX_term
        )
    Y_target = y_selected[4:, :]

    NARX_candidates = []
    candidate_keys = set()
    constant_index = int(np.flatnonzero(np.all(NARX_term[:, :2] == 0, axis=1))[0])
    max_lag = int(np.max(NARX_term[:, 2:4]))
    sample_candidate_results = []

    for i in range(n_selected):
        Phi = Phi_selected[:, :, i]
        target = Y_target[:, i]
        X_centered = Phi - Phi.mean(axis=0)
        scales = np.linalg.norm(X_centered, axis=0)
        usable = np.flatnonzero(scales > 1e-12)
        if len(usable) == 0:
            continue
        X_scaled = X_centered[:, usable] / scales[usable]
        target_centered = target - target.mean()
        _, _, coefficient_path = lars_path(X_scaled, target_centered, method="lar")

        best_error = np.inf
        best_key = None
        best_beta = None
        evaluated_keys = set()
        for step in range(1, coefficient_path.shape[1]):
            coefficients = coefficient_path[:, step]
            tolerance = 1e-10 * np.max(np.abs(coefficients))
            active = usable[np.abs(coefficients) > tolerance]
            if len(active) == 0:
                continue
            key = tuple(sorted([constant_index, *active.tolist()]))
            if key in evaluated_keys:
                continue
            evaluated_keys.add(key)
            columns = np.array(key, dtype=int)
            design = Phi[:, columns]
            column_scales = np.linalg.norm(design, axis=0)
            column_scales[column_scales == 0] = 1.0
            beta_scaled = np.linalg.lstsq(
                design / column_scales, target, rcond=None
            )[0]
            beta = beta_scaled / column_scales
            prediction = recursive_narx(
                y_selected[:, i], u_selected[:, i], NARX_term[columns], beta, max_lag
            )
            if prediction is None:
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                error = np.sum((prediction[max_lag:] - target) ** 2) / np.sum(target ** 2)
            if np.isfinite(error) and error < best_error:
                best_error = error
                best_key = key
                best_beta = beta

        if best_key is None:
            continue
        sample_candidate_results.append({
            "sample_index": int(selected_indices[i]),
            "term_indices": np.array(best_key, dtype=int),
            "beta": best_beta,
            "relative_squared_error": best_error,
        })
        if best_key not in candidate_keys:
            candidate_keys.add(best_key)
            NARX_candidates.append(np.array(best_key, dtype=int))


    # %%
    error_threshold = 1e-3
    max_lag = int(np.max(NARX_term[:, 2:4]))
    candidate_evaluations = []

    for candidate_id, term_indices in enumerate(NARX_candidates, start=1):
        terms = NARX_term[term_indices]
        coefficients_all = np.zeros((len(term_indices), n_train))
        relative_errors = np.full(n_train, np.inf)
        mse_all = np.full(n_train, np.inf)
        for i in range(n_train):
            design = build_narx_matrix(y_train[:, i], u_train[:, i], NARX_term)
            design = design[:, term_indices]
            target = y_train[max_lag:, i]
            scales = np.linalg.norm(design, axis=0)
            scales[scales == 0] = 1.0
            beta = np.linalg.lstsq(design / scales, target, rcond=None)[0] / scales
            coefficients_all[:, i] = beta
            prediction = recursive_narx(
                y_train[:, i], u_train[:, i], terms, beta, max_lag
            )
            if prediction is None:
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                squared_error = np.sum((y_train[:, i] - prediction) ** 2)
                denominator = np.sum((y_train[:, i] - y_train[:, i].mean()) ** 2)
                if denominator > 0 and np.isfinite(squared_error):
                    relative_errors[i] = squared_error / denominator
                    mse_all[i] = squared_error / len(time)
        mean_error = float(np.mean(relative_errors))
        candidate_evaluations.append({
            "candidate_id": candidate_id,
            "term_indices": term_indices.copy(),
            "coefficients": coefficients_all,
            "relative_errors": relative_errors,
            "mean_relative_error": mean_error,
            "mean_mse": float(np.mean(mse_all)),
        })

    eligible_models = [result for result in candidate_evaluations
                       if result["mean_relative_error"] < error_threshold]
    best_model = None
    best_terms = None
    best_coefficients = None
    if not eligible_models:
        print(f"No candidate satisfies mean relative error < {error_threshold:g}.")
    else:
        best_model = min(eligible_models, key=lambda result: (
            len(result["term_indices"]), result["mean_relative_error"]
        ))
        best_terms = NARX_term[best_model["term_indices"]]
        best_coefficients = best_model["coefficients"]
        print(f"Number of terms: {len(best_terms)}")
        print(f"Mean relative error: {best_model['mean_relative_error']:.6g}")
        print("Selected terms (lags are numbers of time steps):")
        for q, (l, m, j, k) in enumerate(best_terms, start=1):
            factors = []
            if l > 0:
                factors.append(f"{response_name}[n-{j}]" + (f"^{l}" if l > 1 else ""))
            if m > 0:
                factors.append((f"u[n-{k}]" if k > 0 else "u[n]")
                               + (f"^{m}" if m > 1 else ""))
            print(f"Term {q}: " + (" * ".join(factors) if factors else "1"))


    if best_model is None:
        return {"status": "no_eligible_narx", "n_large_response": int(n_selected),
                "n_candidates": len(NARX_candidates)}
    return {"status": "ok", "best_model": best_model, "best_terms": best_terms,
            "narx_coefficients": best_coefficients, "n_large_response": int(n_selected),
            "n_candidates": len(NARX_candidates),
            "narx_training_seconds": perf_counter() - training_started}

# %%
pce_setup_started = perf_counter()
p_max = 20
interaction_rank = 2
q_truncation = 1.0
n_variables = samples.shape[1]

normal_mean = np.array([2000.0, 2000.0, 20.0, 40.0, 600.0])
normal_std = np.array([200.0, 200.0, 2.0, 4.0, 60.0])
uniform_lower = np.array([0.09, 1.8 * np.pi])
uniform_upper = np.array([0.11, 2.2 * np.pi])
marginals = [Normal(loc=mean, scale=std)
             for mean, std in zip(normal_mean, normal_std)]
marginals += [Uniform(loc=lower, scale=upper - lower)
              for lower, upper in zip(uniform_lower, uniform_upper)]
input_distribution = JointIndependent(marginals=marginals)

PCE_multi_index = [np.zeros(n_variables, dtype=int)]
for degree in range(1, p_max + 1):
    for variable in range(n_variables):
        alpha = np.zeros(n_variables, dtype=int)
        alpha[variable] = degree
        PCE_multi_index.append(alpha)
    if interaction_rank >= 2:
        for first, second in combinations(range(n_variables), 2):
            for first_degree in range(1, degree):
                alpha = np.zeros(n_variables, dtype=int)
                alpha[first] = first_degree
                alpha[second] = degree - first_degree
                PCE_multi_index.append(alpha)
PCE_multi_index = np.array(PCE_multi_index, dtype=int)

polynomials = PolynomialBasis.construct_arbitrary_basis(
    n_variables, input_distribution, PCE_multi_index
)
pce_polynomial_basis = PolynomialBasis(
    inputs_number=n_variables,
    polynomials_number=len(PCE_multi_index),
    multi_index_set=PCE_multi_index,
    polynomials=polynomials,
    distributions=input_distribution,
)
total_degrees = PCE_multi_index.sum(axis=1)
pce_setup_seconds = perf_counter() - pce_setup_started

# %%
def run_sample_count_comparison():
    comparison_results = {}
    for training_size in training_sizes:
        case_started = perf_counter()
        indices = training_pool_indices[:training_size]
        print(f"\n=== Independent NARX + PCE experiment: N={training_size} ===", flush=True)
        inputs = samples[indices]
        started = perf_counter()
        training_responses = np.empty((len(time), training_size))
        for i, parameters in enumerate(inputs):
            training_responses[:, i] = simulate_quarter_car(parameters, time, initial_state)[:, 0]
        rk4_training_seconds = perf_counter() - started
        print(f"Training data RK4: {rk4_training_seconds:.3f} s", flush=True)
        if not np.allclose(training_responses, y2_all[:, indices], rtol=1e-10, atol=1e-12):
            raise ValueError("Recomputed RK4 data differ from the stored reference.")
        experiment = select_narx_model(indices, inputs, training_responses)
        experiment["train_indices"] = indices.copy()
        experiment["rk4_training_seconds"] = rk4_training_seconds
        comparison_results[training_size] = experiment
        if experiment["status"] != "ok":
            print(f"N={training_size}: no eligible NARX model; "
                  f"large-response samples={experiment['n_large_response']}, "
                  f"candidates={experiment['n_candidates']}", flush=True)
            np.savez(Path(__file__).resolve().parent / f"pce_narx_predictions_{training_size}.npz",
                     status=experiment["status"], train_indices=indices,
                     n_large_response=experiment["n_large_response"], n_candidates=experiment["n_candidates"])
            continue
        targets = experiment["narx_coefficients"].T
        started = perf_counter()
        basis = pce_polynomial_basis.evaluate_basis(inputs)
        basis_seconds = perf_counter() - started
        pce = train_adaptive_pce(basis, targets, inputs)
        experiment.update(pce)
        print(f"Selected sparse PCE models, N={training_size}", flush=True)
        for coefficient_id, result in enumerate(pce["results"], start=1):
            selected = result["term_indices"]
            print(f"NARX coefficient {coefficient_id}: LOO={result['loo_error']:.6e}, "
                  f"terms={len(selected)}, degree={int(total_degrees[selected].max())}")
        started = perf_counter()
        coefficients = np.column_stack([model.predict(samples).reshape(-1) for model in pce["models"]])
        coefficient_seconds = perf_counter() - started
        started = perf_counter()
        terms = experiment["best_terms"]
        lag = int(np.max(terms[:, 2:4]))
        initial_history = np.column_stack([
            simulate_quarter_car(parameters, time[:lag], initial_state)[:, 0]
            for parameters in samples
        ])
        initialization_seconds = perf_counter() - started
        started = perf_counter()
        prediction, failed = predict_pce_narx_population(samples, time, initial_history, terms, coefficients)
        recursive_seconds = perf_counter() - started
        prediction_seconds = coefficient_seconds + initialization_seconds + recursive_seconds
        construction_seconds = experiment["narx_training_seconds"] + pce_setup_seconds + basis_seconds + pce["training_seconds"]
        total_seconds = rk4_training_seconds + construction_seconds + prediction_seconds
        with np.errstate(over="ignore", invalid="ignore"):
            squared_errors = np.sum((y2_all - prediction) ** 2, axis=0)
            denominators = np.sum((y2_all - y2_all.mean(axis=0)) ** 2, axis=0)
            errors = np.full(n_samples, np.inf)
            valid = ~failed & np.isfinite(squared_errors) & (denominators > 0)
            errors[valid] = squared_errors[valid] / denominators[valid]
        experiment.update({"prediction": prediction, "failed": failed, "relative_errors": errors,
                           "pce_setup_seconds": pce_setup_seconds,
                           "basis_seconds": basis_seconds,
                           "coefficient_seconds": coefficient_seconds,
                           "initialization_seconds": initialization_seconds,
                           "recursive_seconds": recursive_seconds,
                           "construction_seconds": construction_seconds,
                           "prediction_seconds": prediction_seconds,
                           "total_seconds": total_seconds,
                           "case_wall_seconds": perf_counter() - case_started})
        result_path = Path(__file__).resolve().parent / f"pce_narx_predictions_{training_size}.npz"
        np.savez(result_path, status="ok", time=time, samples=samples,
                 y_pce_narx_all=prediction, narx_coefficients=coefficients, best_terms=terms,
                 narx_training_coefficients=experiment["narx_coefficients"],
                 pce_multi_index=PCE_multi_index, pce_coefficients=pce["coefficients"],
                 pce_train_indices=indices, narx_train_indices=indices,
                 validation_indices=common_validation_indices, failed_predictions=failed,
                 relative_errors=errors, initial_history=initial_history,
                 rk4_training_seconds=rk4_training_seconds,
                 rk4_reference_seconds=np.nan if rk4_reference_seconds is None else rk4_reference_seconds,
                 pce_setup_seconds=pce_setup_seconds, basis_seconds=basis_seconds,
                 coefficient_seconds=coefficient_seconds, initialization_seconds=initialization_seconds,
                 recursive_seconds=recursive_seconds, construction_seconds=construction_seconds,
                 pce_training_seconds=pce["training_seconds"],
                 narx_training_seconds=experiment["narx_training_seconds"],
                 prediction_seconds=experiment["prediction_seconds"],
                 total_seconds=experiment["total_seconds"])
        print(f"N={training_size}: NARX terms={len(terms)}, "
              f"diverged={np.count_nonzero(failed)}/{n_samples}, "
              f"common validation error={np.mean(errors[common_validation_indices]):.6e}", flush=True)
        print(f"NARX selection={experiment['narx_training_seconds']:.3f} s, "
              f"PCE training={pce['training_seconds']:.3f} s, "
              f"prediction={experiment['prediction_seconds']:.3f} s", flush=True)
        print(f"Total (training RK4 + construction + prediction)={total_seconds:.3f} s; "
              f"prediction initialization RK4={initialization_seconds:.3f} s", flush=True)
        if rk4_reference_seconds is not None:
            print(f"Prediction speedup vs RK4={rk4_reference_seconds / experiment['prediction_seconds']:.2f}x")
            print(f"End-to-end speedup vs RK4={rk4_reference_seconds / total_seconds:.2f}x")

    print(f"Total comparison time before plotting: {perf_counter() - script_started:.3f} s", flush=True)

    # %%
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    successful = {size: result for size, result in comparison_results.items() if result["status"] == "ok"}
    styles = {50: ("green", "-."), 100: ("blue", "--"), 200: ("black", ":")}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, target_time in zip(axes, [5.0, 10.0, None]):
        if target_time is None:
            reference = np.max(np.abs(y2_all), axis=0)
            values = {size: np.max(np.abs(result["prediction"]), axis=0) for size, result in successful.items()}
            title, xlabel = "Maximum absolute displacement", "max |x1(t)| (m)"
        else:
            index = int(np.argmin(np.abs(time - target_time)))
            if not np.isclose(time[index], target_time):
                raise ValueError(f"Time {target_time} s is not on the grid")
            reference = y2_all[index]
            values = {size: result["prediction"][index] for size, result in successful.items()}
            title, xlabel = f"t = {time[index]:.2f} s", "Body displacement x1 (m)"
        paired = np.zeros(n_samples, dtype=bool)
        paired[common_validation_indices] = True
        paired &= np.isfinite(reference)
        for result in successful.values():
            paired &= ~result["failed"]
        for value in values.values():
            paired &= np.isfinite(value)
        curves = {"RK4": reference[paired]}
        curves.update({f"PCE-NARX (N={size})": value[paired] for size, value in values.items()})
        if np.count_nonzero(paired) < 2 or any(np.std(value) == 0 for value in curves.values()):
            ax.set_title(title + ": insufficient finite variation")
            continue
        span = np.ptp(curves["RK4"])
        lower = curves["RK4"].min() - 0.1 * span
        upper = curves["RK4"].max() + 0.1 * span
        if target_time is None:
            lower = max(0.0, lower)
        grid = np.linspace(lower, upper, 500)
        ax.plot(grid, gaussian_kde(curves["RK4"])(grid), color="red", linewidth=1.8, label="RK4")
        for size in successful:
            color, linestyle = styles[size]
            label = f"PCE-NARX (N={size})"
            ax.plot(grid, gaussian_kde(curves[label])(grid), color=color,
                    linestyle=linestyle, linewidth=1.8, label=label)
        outside_text = []
        for size in successful:
            value = curves[f"PCE-NARX (N={size})"]
            outside_text.append(f"N={size}: {np.count_nonzero((value < lower) | (value > upper))} outside view")
        ax.text(0.98, 0.65, "\n".join(outside_text), transform=ax.transAxes,
                ha="right", va="top", fontsize=8)
        ax.set_xlim(lower, upper)
        ax.set_title(f"{title} (paired {np.count_nonzero(paired)}/{len(common_validation_indices)})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Probability density (1/m)")
        ax.legend()
        ax.grid(True, alpha=0.3)
    failed_sizes = [str(size) for size, result in comparison_results.items() if result["status"] != "ok"]
    if failed_sizes:
        fig.suptitle("No eligible NARX model for N=" + ", ".join(failed_sizes))
    else:
        fig.suptitle("PDFs on common non-diverged samples; view zoomed to RK4 range (KDE uses all paired values)")
    fig.tight_layout()
    fig.savefig(Path(__file__).resolve().parent / "pdf_comparison_50.png", dpi=180)
    plot_timing_and_errors(comparison_results)
    save_comparison_summary(comparison_results)
    plt.show()
    return comparison_results


def plot_timing_and_errors(results):
    import matplotlib.pyplot as plt

    output_dir = Path(__file__).resolve().parent
    successful = {size: result for size, result in results.items() if result["status"] == "ok"}
    sizes = list(results)
    x = np.arange(len(sizes))
    fig, ax = plt.subplots(figsize=(10, 5))
    bottom = np.zeros(len(sizes))
    stages = [
        ("rk4_training_seconds", "Training data: RK4", "0.80"),
        ("narx_training_seconds", "NARX selection + OLS", "0.60"),
        ("pce_total_seconds", "PCE basis + regression", "0.40"),
        ("prediction_seconds", f"Prediction ({n_samples:,} inputs)", "0.20"),
    ]
    for key, label, color in stages:
        values = []
        for size in sizes:
            r = successful.get(size)
            if r is None:
                values.append(0.0)
            elif key == "pce_total_seconds":
                values.append(r["pce_setup_seconds"] + r["basis_seconds"] + r["training_seconds"])
            else:
                values.append(r[key])
        ax.bar(x, values, bottom=bottom, width=0.6, color=color, edgecolor="black", label=label)
        bottom += values
    for i, size in enumerate(sizes):
        r = successful.get(size)
        ax.annotate(f"{r['total_seconds']:.2f} s" if r else "No eligible model",
                    (i, bottom[i]), xytext=(0, 5), textcoords="offset points", ha="center")
    if rk4_reference_seconds is not None:
        ax.bar(len(sizes), rk4_reference_seconds, width=0.6, color="white", edgecolor="black", hatch="//")
        ax.annotate(f"{rk4_reference_seconds:.2f} s", (len(sizes), rk4_reference_seconds),
                    xytext=(0, 5), textcoords="offset points", ha="center")
        labels = [f"N={size}" for size in sizes] + [f"MCS RK4\n{n_samples:,} samples"]
    else:
        labels = [f"N={size}" for size in sizes]
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("Training RK4 + model construction + population prediction")
    ax.set_ylim(0, max(ax.get_ylim()[1] * 1.15, 1))
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.text(0.5, 0.02, "MCS: stored RK4 timing. Prediction includes short RK4 initialization.\n"
             "Import, reference-file loading, validation, plotting and saving are excluded.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output_dir / "timing_comparison_50.png", dpi=180)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    means, medians, divergences = [], [], []
    for i, size in enumerate(sizes):
        r = successful.get(size)
        if r is None:
            means.append(np.nan)
            medians.append(np.nan)
            divergences.append(0)
            axes[0].text(i, 0.95, "No eligible model", transform=axes[0].get_xaxis_transform(), ha="center")
            continue
        error = r["relative_errors"][common_validation_indices]
        finite = error[np.isfinite(error)]
        means.append(float(np.mean(finite)) if finite.size else np.nan)
        medians.append(float(np.median(finite)) if finite.size else np.nan)
        divergences.append(int(np.count_nonzero(r["failed"][common_validation_indices])))
        full_mean = np.mean(error)
        full_text = f"{full_mean:.3e}" if np.isfinite(full_mean) else "inf"
        axes[0].text(i, 0.97, f"Full mean: {full_text}\nFinite: {len(finite)}/{len(error)}",
                     transform=axes[0].get_xaxis_transform(), ha="center", va="top", fontsize=9)
    axes[0].plot(x, means, "o-", label="Mean (finite errors only)")
    axes[0].plot(x, medians, "s--", label="Median (finite errors only)")
    if any(np.isfinite(v) and v > 0 for v in means + medians):
        axes[0].set_yscale("log")
        low, high = axes[0].get_ylim()
        axes[0].set_ylim(low, high * 5)
    axes[0].set_title("Normalized squared trajectory error")
    axes[0].set_ylabel("sum((RK4 - prediction)^2) / sum((RK4 - mean(RK4))^2)")
    axes[0].legend(loc="lower left", fontsize=9)
    axes[0].grid(True, alpha=0.2)
    axes[1].bar(x, divergences, color="0.6", edgecolor="black")
    for i, (size, count) in enumerate(zip(sizes, divergences)):
        label = str(count) if size in successful else "No eligible model"
        axes[1].text(i, count + 0.05, label, ha="center")
    axes[1].set_ylim(0, max(1, max(divergences, default=0) * 1.25))
    axes[1].set_title(f"Numerically diverged / {len(common_validation_indices):,} validation samples")
    axes[1].set_ylabel("Number of samples")
    for ax in axes:
        ax.set_xticks(x, [str(size) for size in sizes])
        ax.set_xlabel("Training samples")
        ax.set_xlim(-0.5, len(sizes) - 0.5)
    fig.suptitle("Common held-out validation set; divergent cases retain infinite full-set error")
    fig.tight_layout()
    fig.savefig(output_dir / "error_comparison_50.png", dpi=180)


def save_comparison_summary(results):
    import json

    summary = {
        "training_sizes": list(training_sizes),
        "validation_size": len(common_validation_indices),
        "prediction_size": n_samples,
        "mcs_rk4_seconds": rk4_reference_seconds,
        "mcs_timing_source": "quarter_car_data.npz: rk4_seconds (previous measurement)",
        "total_definition": "training RK4 + NARX + PCE setup/basis/regression + prediction including initialization RK4",
        "excluded_from_total": "imports, reference file loading, validation, saving and plotting",
        "cases": [],
    }
    for size, r in results.items():
        row = {"training_size": size, "status": r["status"], "train_indices": r["train_indices"].tolist()}
        if r["status"] == "ok":
            error = r["relative_errors"][common_validation_indices]
            finite = error[np.isfinite(error)]
            mean = float(np.mean(error))
            row.update({
                "narx_terms": len(r["best_terms"]),
                "diverged_population": int(np.count_nonzero(r["failed"])),
                "diverged_validation": int(np.count_nonzero(r["failed"][common_validation_indices])),
                "mean_relative_error": mean if np.isfinite(mean) else "inf",
                "finite_validation_count": len(finite),
                "finite_mean_relative_error": float(np.mean(finite)) if finite.size else None,
                "finite_median_relative_error": float(np.median(finite)) if finite.size else None,
            })
            for key in ("rk4_training_seconds", "narx_training_seconds", "pce_setup_seconds", "basis_seconds",
                        "training_seconds", "coefficient_seconds", "initialization_seconds", "recursive_seconds",
                        "construction_seconds", "prediction_seconds", "total_seconds", "case_wall_seconds"):
                row[key] = r[key]
        summary["cases"].append(row)
    path = Path(__file__).resolve().parent / "comparison_50_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Saved comparison summary: {path}", flush=True)


if __name__ == "__main__":
    run_sample_count_comparison()
