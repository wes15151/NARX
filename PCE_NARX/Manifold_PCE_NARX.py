from pathlib import Path
from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.linear_model import lars_path
from UQpy.distributions import Normal, Uniform, JointIndependent
from UQpy.surrogates.polynomial_chaos.polynomials.baseclass.PolynomialBasis import PolynomialBasis
from UQpy.surrogates.polynomial_chaos.regressions import LeastAngleRegression, LeastSquareRegression
from UQpy.surrogates.polynomial_chaos.PolynomialChaosExpansion import PolynomialChaosExpansion
from threadpoolctl import threadpool_limits


data_path = Path(__file__).resolve().parent / "quarter_car_data.npz"

if not data_path.exists():
    raise FileNotFoundError(
        "Run generate_quarter_car_data.py first to create quarter_car_data.npz"
    )

with np.load(data_path, allow_pickle=False) as data:
    time = data["time"]
    samples = data["samples"]
    y1_all = data["y1_all"]
    y2_all = data["y2_all"]


N_TRAIN = 50
TRAINING_SEED = 42

rng = np.random.default_rng(TRAINING_SEED)
training_indices = rng.choice(samples.shape[0], size=N_TRAIN, replace=False)

samples_train = samples[training_indices, :]
y1_train = y1_all[:, training_indices]
y2_train = y2_all[:, training_indices]


N_SELECTED = 15
y1_peak_train = np.max(np.abs(y1_train), axis=0)
selected_positions = np.argsort(-y1_peak_train, kind="stable")[:N_SELECTED]
selected_indices = training_indices[selected_positions]

samples_selected = samples_train[selected_positions, :]
y1_selected = y1_train[:, selected_positions]
y2_selected = y2_train[:, selected_positions]
y1_peak_selected = y1_peak_train[selected_positions]


# Each row is [y1_power, u_power, y1_lag, u_lag].
y1_narx_terms = []

for y1_power in range(4):
    for u_power in range(2):
        if y1_power + u_power > 3:
            continue

        y1_lags = range(1, 4) if y1_power > 0 else [0]
        u_lags = range(3) if u_power > 0 else [0]

        for y1_lag in y1_lags:
            for u_lag in u_lags:
                y1_narx_terms.append(
                    (y1_power, u_power, y1_lag, u_lag)
                )

y1_narx_terms = np.array(y1_narx_terms, dtype=int)


def predict_y1_recursive(y1_initial, u, terms, beta):
    max_lag = 3

    if len(y1_initial) < max_lag:
        raise ValueError("y1_initial must contain at least 3 values.")
    if len(beta) != len(terms):
        raise ValueError("beta and terms must have the same length.")

    y1_prediction = np.full(len(u), np.nan)
    y1_prediction[:max_lag] = y1_initial[:max_lag]

    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(max_lag, len(u)):
            y1_next = 0.0

            for q, (y1_power, u_power, y1_lag, u_lag) in enumerate(terms):
                basis_value = 1.0

                if y1_power > 0:
                    basis_value *= y1_prediction[k - y1_lag] ** y1_power
                if u_power > 0:
                    basis_value *= u[k - u_lag] ** u_power

                y1_next += beta[q] * basis_value

            if not np.isfinite(y1_next):
                break

            y1_prediction[k] = y1_next

    return y1_prediction


def build_y1_narx_matrix(y1, u, terms):
    indices = np.arange(3, len(y1))
    design = np.ones((len(indices), len(terms)))

    for q, (y1_power, u_power, y1_lag, u_lag) in enumerate(terms):
        design[:, q] = (
            y1[indices - y1_lag] ** y1_power
            * u[indices - u_lag] ** u_power
        )

    return design


u_selected = samples_selected[:, 5] * np.sin(
    time[:, None] * samples_selected[:, 6]
)

y1_narx_candidates = []
y1_sample_candidate_results = []
candidate_keys = set()
constant_index = int(
    np.flatnonzero(np.all(y1_narx_terms[:, :2] == 0, axis=1))[0]
)

for i in range(len(selected_indices)):
    y1 = y1_selected[:, i]
    u = u_selected[:, i]
    design_all = build_y1_narx_matrix(y1, u, y1_narx_terms)
    target = y1[3:]

    centered = design_all - design_all.mean(axis=0)
    scales = np.linalg.norm(centered, axis=0)
    usable = np.flatnonzero(scales > 1e-12)
    if len(usable) == 0:
        continue

    _, _, coefficient_path = lars_path(
        centered[:, usable] / scales[usable],
        target - target.mean(),
        method="lar",
    )

    best_error = np.inf
    best_key = None
    best_beta = None
    evaluated_keys = set()

    for step in range(1, coefficient_path.shape[1]):
        path_beta = coefficient_path[:, step]
        tolerance = 1e-10 * np.max(np.abs(path_beta))
        active = usable[np.abs(path_beta) > tolerance]
        if len(active) == 0:
            continue

        key = tuple(sorted([constant_index, *active.tolist()]))
        if key in evaluated_keys:
            continue
        evaluated_keys.add(key)

        columns = np.array(key, dtype=int)
        design = design_all[:, columns]
        column_scales = np.linalg.norm(design, axis=0)
        column_scales[column_scales == 0] = 1.0
        beta = np.linalg.lstsq(
            design / column_scales, target, rcond=None
        )[0] / column_scales

        prediction = predict_y1_recursive(y1[:3], u, y1_narx_terms[columns], beta)
        if not np.all(np.isfinite(prediction)):
            continue

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            error = np.sum((prediction[3:] - target) ** 2) / np.sum(target ** 2)

        if np.isfinite(error) and error < best_error:
            best_error = float(error)
            best_key = key
            best_beta = beta

    if best_key is None:
        continue

    y1_sample_candidate_results.append({
        "sample_index": int(selected_indices[i]),
        "term_indices": np.array(best_key, dtype=int),
        "beta": best_beta,
        "relative_squared_error": best_error,
    })

    if best_key not in candidate_keys:
        candidate_keys.add(best_key)
        y1_narx_candidates.append(np.array(best_key, dtype=int))


NARX_ERROR_THRESHOLD = 1e-3
u_train = samples_train[:, 5] * np.sin(time[:, None] * samples_train[:, 6])
y1_candidate_evaluations = []

for candidate_id, term_indices in enumerate(y1_narx_candidates, start=1):
    terms = y1_narx_terms[term_indices]
    coefficients = np.zeros((len(terms), N_TRAIN))
    relative_errors = np.full(N_TRAIN, np.inf)

    for i in range(N_TRAIN):
        y1 = y1_train[:, i]
        u = u_train[:, i]
        design = build_y1_narx_matrix(y1, u, terms)
        scales = np.linalg.norm(design, axis=0)
        scales[scales == 0] = 1.0
        beta = np.linalg.lstsq(design / scales, y1[3:], rcond=None)[0] / scales
        coefficients[:, i] = beta

        prediction = predict_y1_recursive(y1[:3], u, terms, beta)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            denominator = np.sum((y1 - y1.mean()) ** 2)
            error = np.sum((y1 - prediction) ** 2) / denominator
        if np.isfinite(error):
            relative_errors[i] = error

    y1_candidate_evaluations.append({
        "candidate_id": candidate_id,
        "term_indices": term_indices.copy(),
        "coefficients": coefficients,
        "relative_errors": relative_errors,
        "mean_relative_error": float(relative_errors.mean()),
    })

eligible_candidates = [
    result for result in y1_candidate_evaluations
    if result["mean_relative_error"] <= NARX_ERROR_THRESHOLD
]
if not eligible_candidates:
    raise RuntimeError("No NARX candidate satisfies mean recursive error <= 1e-3.")

y1_best_candidate = min(
    eligible_candidates,
    key=lambda result: (len(result["term_indices"]), result["mean_relative_error"]),
)
y1_best_terms = y1_narx_terms[y1_best_candidate["term_indices"]]
y1_narx_coefficients = y1_best_candidate["coefficients"]

print(f"\nSelected NARX candidate: {y1_best_candidate['candidate_id']}")
print(f"Number of terms: {len(y1_best_terms)}")
print(f"Mean recursive error (50 training samples): {y1_best_candidate['mean_relative_error']:.6e}")
for term_id, (y1_power, u_power, y1_lag, u_lag) in enumerate(y1_best_terms, start=1):
    factors = []
    if y1_power:
        factor = f"y1(k-{y1_lag})"
        factors.append(factor + (f"^{y1_power}" if y1_power > 1 else ""))
    if u_power:
        factor = "u(k)" if u_lag == 0 else f"u(k-{u_lag})"
        factors.append(factor + (f"^{u_power}" if u_power > 1 else ""))
    print(f"  Term {term_id}: " + (" * ".join(factors) if factors else "1"))


# Sparse PCE: beta_j(theta) = sum_alpha c[j, alpha] * Psi_alpha(theta).
P_MAX = 20
INTERACTION_RANK = 2
Q_TRUNCATION = 1.0
n_variables = samples_train.shape[1]

normal_mean = [2000.0, 2000.0, 20.0, 40.0, 600.0]
normal_std = [200.0, 200.0, 2.0, 4.0, 60.0]
marginals = [Normal(loc=mean, scale=std) for mean, std in zip(normal_mean, normal_std)]
marginals += [Uniform(loc=0.09, scale=0.02),
              Uniform(loc=1.8 * np.pi, scale=0.4 * np.pi)]
input_distribution = JointIndependent(marginals=marginals)

# Enumerate the requested r=2, q=1 basis (not a general-q truncation routine).
pce_multi_index = [np.zeros(n_variables, dtype=int)]
for degree in range(1, P_MAX + 1):
    for variable in range(n_variables):
        alpha = np.zeros(n_variables, dtype=int)
        alpha[variable] = degree
        pce_multi_index.append(alpha)
    for first, second in combinations(range(n_variables), INTERACTION_RANK):
        for first_degree in range(1, degree):
            alpha = np.zeros(n_variables, dtype=int)
            alpha[first] = first_degree
            alpha[second] = degree - first_degree
            pce_multi_index.append(alpha)
pce_multi_index = np.array(pce_multi_index, dtype=int)
total_degrees = pce_multi_index.sum(axis=1)

polynomials = PolynomialBasis.construct_arbitrary_basis(
    n_variables, input_distribution, pce_multi_index
)
pce_basis = PolynomialBasis(
    inputs_number=n_variables,
    polynomials_number=len(pce_multi_index),
    multi_index_set=pce_multi_index,
    polynomials=polynomials,
    distributions=input_distribution,
)
pce_design_train = pce_basis.evaluate_basis(samples_train)


@threadpool_limits.wrap(limits=1, user_api="blas")
def fit_sparse_pce_degree(basis, target, inputs):
    n = len(target)
    centered = basis - basis.mean(axis=0)
    scales = np.linalg.norm(centered, axis=0)
    usable = np.flatnonzero(scales > 1e-12)
    supports = [np.array([0], dtype=int)]

    if len(usable) and np.var(target) > 0:
        regression = LeastAngleRegression(
            fit_intercept=False, n_nonzero_coefs=min(n - 2, len(usable))
        )
        regression.run(inputs, target - target.mean(), centered[:, usable] / scales[usable])
        seen = {(0,)}
        for path_beta in regression.Beta_path.T:
            tolerance = 1e-10 * np.max(np.abs(path_beta))
            active = usable[np.abs(path_beta) > tolerance]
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
        coefficients = (right.T @ ((left.T @ target) / singular)) / column_scales
        leverage = np.sum(left ** 2, axis=1)
        if np.any(1 - leverage <= 1e-10):
            continue
        residual = target - design @ coefficients
        loo = (np.sum((residual / (1 - leverage)) ** 2) / variance_sum
               if variance_sum > 0 else 0.0)
        if np.isfinite(loo) and (best is None or loo < best["loo_error"]):
            best = {"support": support, "coefficients": coefficients,
                    "loo_error": float(loo)}

    if best is None:
        raise ValueError("No numerically valid sparse PCE fit was found.")
    return best


def train_coefficient_pces(narx_coefficients, response_name):
    models, results = [], []
    coefficients = np.zeros((len(pce_multi_index), narx_coefficients.shape[0]))

    for coefficient_id in range(narx_coefficients.shape[0]):
        target = narx_coefficients[coefficient_id, :]
        best_result = None
        degree_history = []

        for degree in range(1, P_MAX + 1):
            columns = np.flatnonzero(total_degrees <= degree)
            result = fit_sparse_pce_degree(pce_design_train[:, columns], target, samples_train)
            result["term_indices"] = columns[result["support"]]
            result["search_degree"] = degree
            degree_history.append({"degree": degree, "loo_error": result["loo_error"],
                                   "n_terms": len(result["support"])})
            if best_result is None or result["loo_error"] < best_result["loo_error"]:
                best_result = result

        best_result["degree_history"] = degree_history
        indices = best_result["term_indices"]
        sparse_basis = PolynomialBasis(
            inputs_number=n_variables,
            polynomials_number=len(indices),
            multi_index_set=pce_multi_index[indices],
            polynomials=[polynomials[index] for index in indices],
            distributions=input_distribution,
        )
        model = PolynomialChaosExpansion(sparse_basis, LeastSquareRegression())
        model.set_data(samples_train, target)
        model.coefficients = best_result["coefficients"].reshape(-1, 1)
        model.outputs_number = 1
        models.append(model)
        results.append(best_result)
        coefficients[indices, coefficient_id] = best_result["coefficients"]

        print(f"{response_name} NARX coefficient {coefficient_id + 1}: "
              f"LOO error={best_result['loo_error']:.6e}, "
              f"PCE terms={len(indices)}, maximum degree={total_degrees[indices].max()}")

    return models, results, coefficients


y1_pce_models, y1_pce_results, y1_pce_coefficients = train_coefficient_pces(
    y1_narx_coefficients, "y1"
)


# Each row: [y1_power, y2_power, u_power, y1_lag, y2_lag, u_lag].
# Basis: y1(k-j)^a * y2(k-h)^b * u(k-r)^m, with a+b+m <= 3.
Y2_NARX_INTERACTION_RANK = 2
y2_narx_terms = []

for y1_power in range(4):
    for y2_power in range(4):
        for u_power in range(2):
            if y1_power + y2_power + u_power > 3:
                continue
            interaction_rank = sum(
                power > 0 for power in (y1_power, y2_power, u_power)
            )
            if interaction_rank > Y2_NARX_INTERACTION_RANK:
                continue

            y1_lags = range(3) if y1_power > 0 else [0]
            y2_lags = range(1, 4) if y2_power > 0 else [0]
            u_lags = range(2) if u_power > 0 else [0]

            for y1_lag in y1_lags:
                for y2_lag in y2_lags:
                    for u_lag in u_lags:
                        y2_narx_terms.append(
                            (y1_power, y2_power, u_power,
                             y1_lag, y2_lag, u_lag)
                        )

y2_narx_terms = np.array(y2_narx_terms, dtype=int)
Y2_NARX_ERROR_THRESHOLD = 1e-3


def build_y2_narx_matrix(y1, y2, u, terms):
    indices = np.arange(3, len(y2))
    design = np.ones((len(indices), len(terms)))
    for q, (a, b, m, j, h, r) in enumerate(terms):
        if a:
            design[:, q] *= y1[indices - j] ** a
        if b:
            design[:, q] *= y2[indices - h] ** b
        if m:
            design[:, q] *= u[indices - r] ** m
    return design


def predict_y2_recursive(y2_initial, y1_prediction, u, terms, beta):
    if len(y2_initial) < 3:
        raise ValueError("y2_initial must contain at least 3 values.")
    if len(y1_prediction) != len(u) or len(beta) != len(terms):
        raise ValueError("Inconsistent input or coefficient lengths.")
    prediction = np.full(len(u), np.nan)
    prediction[:3] = y2_initial[:3]
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(3, len(u)):
            next_value = 0.0
            for q, (a, b, m, j, h, r) in enumerate(terms):
                value = 1.0
                if a:
                    value *= y1_prediction[k - j] ** a
                if b:
                    value *= prediction[k - h] ** b
                if m:
                    value *= u[k - r] ** m
                next_value += beta[q] * value
            if not np.isfinite(next_value):
                break
            prediction[k] = next_value
    return prediction


# Apply the trained y1 PCE-NARX only to the 50 training inputs.
y1_beta_train = np.column_stack([
    model.predict(samples_train).reshape(-1) for model in y1_pce_models
])
y1_prediction_train = np.column_stack([
    predict_y1_recursive(y1_train[:3, i], u_train[:, i], y1_best_terms, y1_beta_train[i])
    for i in range(N_TRAIN)
])
if not np.all(np.isfinite(y1_prediction_train)):
    raise RuntimeError("Predicted y1 is nonfinite at a training input; y2 candidate generation stopped.")

y2_peak_train = np.max(np.abs(y2_train), axis=0)
y2_selected_positions = np.argsort(-y2_peak_train, kind="stable")[:N_SELECTED]
y2_selected_indices = training_indices[y2_selected_positions]

y2_narx_candidates = []
y2_sample_candidate_results = []
y2_candidate_keys = set()
y2_constant_index = int(np.flatnonzero(np.all(y2_narx_terms[:, :3] == 0, axis=1))[0])
print(f"\ny2: {len(y2_selected_positions)}/{N_TRAIN} training trajectories "
      "selected by largest max(abs(y2)).", flush=True)

for sample_number, i in enumerate(y2_selected_positions, start=1):
    print(f"y2 LARS: sample {sample_number}/{len(y2_selected_positions)}", flush=True)
    y1 = y1_prediction_train[:, i]
    y2 = y2_train[:, i]
    u = u_train[:, i]
    design_all = build_y2_narx_matrix(y1, y2, u, y2_narx_terms)
    target = y2[3:]
    centered = design_all - design_all.mean(axis=0)
    scales = np.linalg.norm(centered, axis=0)
    usable = np.flatnonzero(scales > 1e-12)
    if len(usable) == 0:
        continue
    _, _, coefficient_path = lars_path(
        centered[:, usable] / scales[usable], target - target.mean(), method="lar"
    )

    best_error, best_key, best_beta = np.inf, None, None
    evaluated_keys = set()
    for step in range(1, coefficient_path.shape[1]):
        path_beta = coefficient_path[:, step]
        active = usable[np.abs(path_beta) > 1e-10 * np.max(np.abs(path_beta))]
        if len(active) == 0:
            continue
        key = tuple(sorted([y2_constant_index, *active.tolist()]))
        if key in evaluated_keys:
            continue
        evaluated_keys.add(key)
        columns = np.array(key, dtype=int)
        design = design_all[:, columns]
        column_scales = np.linalg.norm(design, axis=0)
        column_scales[column_scales == 0] = 1.0
        beta = np.linalg.lstsq(design / column_scales, target, rcond=None)[0] / column_scales
        prediction = predict_y2_recursive(y2[:3], y1, u, y2_narx_terms[columns], beta)
        if not np.all(np.isfinite(prediction)):
            continue
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            # Use the same normalized squared trajectory error as final selection.
            denominator = np.sum((y2 - y2.mean()) ** 2)
            error = np.sum((y2 - prediction) ** 2) / denominator
        if not np.isfinite(error) or error > Y2_NARX_ERROR_THRESHOLD:
            continue

        # Prefer the smallest qualifying support, then the lower error.
        if best_key is None or (len(key), error) < (len(best_key), best_error):
            best_error, best_key, best_beta = float(error), key, beta

    if best_key is None:
        continue
    y2_sample_candidate_results.append({
        "sample_index": int(training_indices[i]),
        "term_indices": np.array(best_key, dtype=int),
        "beta": best_beta,
        "relative_squared_error": best_error,
    })
    if best_key not in y2_candidate_keys:
        y2_candidate_keys.add(best_key)
        y2_narx_candidates.append(np.array(best_key, dtype=int))

print(f"y2: {len(y2_narx_candidates)} unique NARX structure candidates.", flush=True)


y2_candidate_evaluations = []

for candidate_id, term_indices in enumerate(y2_narx_candidates, start=1):
    print(f"y2 OLS evaluation: candidate {candidate_id}/{len(y2_narx_candidates)}",
          flush=True)
    terms = y2_narx_terms[term_indices]
    coefficients = np.zeros((len(terms), N_TRAIN))
    relative_errors = np.full(N_TRAIN, np.inf)

    for i in range(N_TRAIN):
        y1 = y1_prediction_train[:, i]
        y2 = y2_train[:, i]
        u = u_train[:, i]
        design = build_y2_narx_matrix(y1, y2, u, terms)
        scales = np.linalg.norm(design, axis=0)
        scales[scales == 0] = 1.0
        beta = np.linalg.lstsq(design / scales, y2[3:], rcond=None)[0] / scales
        coefficients[:, i] = beta

        prediction = predict_y2_recursive(y2[:3], y1, u, terms, beta)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            denominator = np.sum((y2 - y2.mean()) ** 2)
            error = np.sum((y2 - prediction) ** 2) / denominator
        if np.isfinite(error):
            relative_errors[i] = error

    y2_candidate_evaluations.append({
        "candidate_id": candidate_id,
        "term_indices": term_indices.copy(),
        "coefficients": coefficients,
        "relative_errors": relative_errors,
        "mean_relative_error": float(relative_errors.mean()),
    })

y2_eligible_candidates = [
    result for result in y2_candidate_evaluations
    if result["mean_relative_error"] <= Y2_NARX_ERROR_THRESHOLD
]
if not y2_eligible_candidates:
    raise RuntimeError(
        f"No y2 NARX candidate satisfies mean recursive error <= {Y2_NARX_ERROR_THRESHOLD:g}."
    )

y2_best_candidate = min(
    y2_eligible_candidates,
    key=lambda result: (len(result["term_indices"]), result["mean_relative_error"]),
)
y2_best_terms = y2_narx_terms[y2_best_candidate["term_indices"]]
y2_narx_coefficients = y2_best_candidate["coefficients"]

print(f"\nSelected y2 NARX candidate: {y2_best_candidate['candidate_id']}")
print(f"Number of terms: {len(y2_best_terms)}")
print(f"Mean recursive error ({N_TRAIN} training samples): "
      f"{y2_best_candidate['mean_relative_error']:.6e}")

for term_id, (a, b, m, j, h, r) in enumerate(y2_best_terms, start=1):
    factors = []
    for name, power, lag in (("y1", a, j), ("y2", b, h), ("u", m, r)):
        if power:
            factor = f"{name}(k-{lag})" if lag else f"{name}(k)"
            factors.append(factor + (f"^{power}" if power > 1 else ""))
    print(f"  Term {term_id}: " + (" * ".join(factors) if factors else "1"))


print("\ny2: training adaptive sparse PCEs for the selected NARX coefficients...",
      flush=True)
y2_pce_models, y2_pce_results, y2_pce_coefficients = train_coefficient_pces(
    y2_narx_coefficients, "y2"
)


def predict_y1_population(time, inputs, initial_history, terms, coefficients):
    prediction = np.full((len(time), len(inputs)), np.nan)
    prediction[:3] = initial_history
    failed = ~np.all(np.isfinite(initial_history), axis=0)
    failed |= ~np.all(np.isfinite(coefficients), axis=1)

    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(3, len(time)):
            next_value = np.zeros(len(inputs))
            for q, (a, m, j, r) in enumerate(terms):
                value = np.ones(len(inputs))
                if a:
                    value *= prediction[k - j] ** a
                if m:
                    road = inputs[:, 5] * np.sin(inputs[:, 6] * time[k - r])
                    value *= road ** m
                next_value += coefficients[:, q] * value
            failed |= ~np.isfinite(next_value)
            next_value[failed] = np.nan
            prediction[k] = next_value
            completed = k - 2
            total_steps = len(time) - 3
            if completed % 100 == 0 or completed == total_steps:
                print(f"y1 recursive prediction: {completed}/{total_steps} time steps; "
                      f"invalid={failed.sum()}/{len(inputs)}", flush=True)
    return prediction, failed


def predict_y2_population(time, inputs, initial_history, y1_prediction,
                          y1_failed, terms, coefficients):
    prediction = np.full((len(time), len(inputs)), np.nan)
    prediction[:3] = initial_history
    failed = y1_failed.copy()
    failed |= ~np.all(np.isfinite(initial_history), axis=0)
    failed |= ~np.all(np.isfinite(coefficients), axis=1)

    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(3, len(time)):
            next_value = np.zeros(len(inputs))
            for q, (a, b, m, j, h, r) in enumerate(terms):
                value = np.ones(len(inputs))
                if a:
                    value *= y1_prediction[k - j] ** a
                if b:
                    value *= prediction[k - h] ** b
                if m:
                    road = inputs[:, 5] * np.sin(inputs[:, 6] * time[k - r])
                    value *= road ** m
                next_value += coefficients[:, q] * value
            failed |= ~np.isfinite(next_value)
            next_value[failed] = np.nan
            prediction[k] = next_value
            completed = k - 2
            total_steps = len(time) - 3
            if completed % 100 == 0 or completed == total_steps:
                print(f"y2 recursive prediction: {completed}/{total_steps} time steps; "
                      f"invalid={failed.sum()}/{len(inputs)}", flush=True)
    return prediction, failed


print(f"\nPredicting y1 for all {len(samples):,} inputs...", flush=True)
y1_beta_all = np.column_stack([
    model.predict(samples).reshape(-1) for model in y1_pce_models
])
# Stored RK4 responses supply only the first three initial values.
y1_prediction_all, y1_failed_all = predict_y1_population(
    time, samples, y1_all[:3], y1_best_terms, y1_beta_all
)

print(f"Predicting y2 using predicted y1 for all {len(samples):,} inputs...", flush=True)
y2_beta_all = np.column_stack([
    model.predict(samples).reshape(-1) for model in y2_pce_models
])
y2_prediction_all, y2_failed_all = predict_y2_population(
    time, samples, y2_all[:3], y1_prediction_all, y1_failed_all,
    y2_best_terms, y2_beta_all
)
print(f"y1 numerically invalid: {y1_failed_all.sum()}/{len(samples)}")
print(f"y2 numerically invalid (including upstream y1): {y2_failed_all.sum()}/{len(samples)}")


# Compare on the same finite held-out inputs; the 50 training inputs are excluded.
held_out = np.ones(len(samples), dtype=bool)
held_out[training_indices] = False
paired = held_out & ~y2_failed_all
paired &= np.all(np.isfinite(y2_prediction_all), axis=0)
paired &= np.all(np.isfinite(y2_all), axis=0)

if paired.sum() >= 2:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, target_time in zip(axes, (5.0, 10.0, None)):
        if target_time is None:
            actual = np.max(np.abs(y2_all[:, paired]), axis=0)
            estimated = np.max(np.abs(y2_prediction_all[:, paired]), axis=0)
            title, xlabel = "Maximum absolute y2 displacement", "max |y2(t)| (m)"
        else:
            index = int(np.argmin(np.abs(time - target_time)))
            if not np.isclose(time[index], target_time):
                raise ValueError(f"Time {target_time} s is not in the stored time grid.")
            actual, estimated = y2_all[index, paired], y2_prediction_all[index, paired]
            title, xlabel = f"y2 at t={target_time:g} s", "y2 displacement (m)"

        span = max(float(np.ptp(actual)), 1e-10)
        lower, upper = actual.min() - .1 * span, actual.max() + .1 * span
        if target_time is None:
            lower = max(0.0, lower)
        pdf_grid = np.linspace(lower, upper, 600)

        for values, style, label in ((actual, "r-", "RK4 reference"),
                                     (estimated, "b--", "PCE-NARX")):
            if np.ptp(values) == 0:
                print(f"{title}: KDE unavailable for constant {label} values.")
                continue
            # KDE uses every paired finite value, including values outside the view.
            try:
                kde = gaussian_kde(values, bw_method="scott")
                density = kde(pdf_grid)
            except (np.linalg.LinAlgError, ValueError) as error:
                print(f"{title}: KDE unavailable for {label}: {error}")
                continue
            ax.plot(pdf_grid, density, style, linewidth=1.5, label=label)

        outside = np.count_nonzero((estimated < lower) | (estimated > upper))
        ax.text(.98, .72, f"PCE-NARX: {outside} outside view",
                transform=ax.transAxes, ha="right", fontsize=8)
        ax.set(title=title, xlabel=xlabel, ylabel="Probability density (1/m)",
               xlim=(lower, upper))
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle(f"y2 PDFs: common finite held-out inputs {paired.sum():,}/{held_out.sum():,}; "
                 f"excluded {held_out.sum() - paired.sum():,}")
    fig.tight_layout()
    plt.show()
else:
    print("PDF comparison unavailable: fewer than two common finite held-out trajectories.")




