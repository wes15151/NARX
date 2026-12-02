"""Compare trajectory IVR and random sample selection at equal RK4 budgets."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from compare_cv_structure_random import adaptive, evaluate, select_and_fit
from quarter_car_prediction import initial_y2_history, load_rk4_step


SEEDS = (6, 7, 8, 9, 10)
N_INITIAL = 50
N_FINAL = 100
N_REFERENCE = 512
UPDATE_INTERVAL = 5
CHECKPOINTS = tuple(range(N_INITIAL, N_FINAL + 1, UPDATE_INTERVAL))
N_VALIDATION = 10_000
VALIDATION_SEED = 20261202
BATCH_SIZE = 2048
OUTPUT = (Path(__file__).resolve().parent / "results"
          / f"ivr_random_learning_curves_{N_INITIAL}_to_{N_FINAL}_ref_{N_REFERENCE}")
BASELINE_128 = (OUTPUT.parent / f"ivr_random_learning_curves_{N_INITIAL}_to_{N_FINAL}"
                / "all_seed_rmse.npz")
LABELS = tuple(f"Initial {N_INITIAL} + {method} {N_FINAL - N_INITIAL}"
               for method in ("IVR", "Random"))


def trajectory_weights(inputs, time, history, terms, coefficients):
    """Return time means of squared recursive sensitivities for each input and term."""
    lag = len(history)
    history = history.copy()
    derivatives = np.zeros((lag, *coefficients.shape))
    weights = np.zeros_like(coefficients)
    road = inputs[:, 5] * np.sin(time[:, None] * inputs[:, 6])
    failed = np.zeros(len(inputs), dtype=bool)
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(lag, len(time)):
            y = np.zeros(len(inputs))
            sensitivity = np.zeros_like(coefficients)
            for q, (power, input_power, delay, input_delay) in enumerate(terms):
                prev = (k - delay) % lag
                past_y = history[prev]
                forcing = road[k - input_delay] ** input_power
                basis = past_y ** power * forcing
                y += coefficients[:, q] * basis
                sensitivity[:, q] += basis
                if power:
                    local = coefficients[:, q] * power * past_y ** (power - 1) * forcing
                    sensitivity += local[:, None] * derivatives[prev]
            weights += (sensitivity / np.sqrt(len(time))) ** 2
            failed |= ~np.isfinite(y) | ~np.isfinite(weights).all(axis=1)
            y[failed] = 0
            sensitivity[failed] = 0
            weights[failed] = 0
            history[k % lag] = y
            derivatives[k % lag] = sensitivity
    if failed.all():
        raise RuntimeError("All IVR reference trajectories have nonfinite sensitivities.")
    return weights, failed


def ivr_scores(fitted, candidates, references, weights):
    """Average posterior variance reduction over reference inputs."""
    train = fitted["scaled_inputs"]
    mean, std = fitted["input_mean"], fitted["input_std"]
    candidates = (candidates - mean) / std
    references = (references - mean) / std
    train_ref = cdist(train, references, "sqeuclidean")
    scores = np.zeros(len(candidates))
    for j, gp in enumerate(fitted["models"]):
        if not np.any(weights[:, j]):
            continue
        scale = -0.5 / gp["length_scale"] ** 2
        signal = gp["signal_variance"]
        lower = gp["cholesky"]
        ref_projection = solve_triangular(
            lower, signal * np.exp(scale * train_ref), lower=True
        )
        for start in range(0, len(candidates), BATCH_SIZE):
            stop = min(start + BATCH_SIZE, len(candidates))
            batch = candidates[start:stop]
            projection = solve_triangular(
                lower, signal * np.exp(scale * cdist(train, batch, "sqeuclidean")),
                lower=True,
            )
            covariance = signal * np.exp(scale * cdist(references, batch, "sqeuclidean"))
            covariance -= ref_projection.T @ projection
            variance = signal - np.sum(projection ** 2, axis=0)
            denominator = np.maximum(variance, 0) + gp["jitter"]
            scores[start:stop] += (weights[:, j] @ (covariance ** 2)) / denominator
    scores /= len(references)
    if not np.isfinite(scores).all():
        raise RuntimeError("Nonfinite IVR scores.")
    return scores


def enrich(initial, inputs, responses, time, pool, *, references=None,
           history=None, random_additions=None):
    indices, terms, coefficients, fitted = initial
    indices = indices.copy()
    checkpoints = [dict(indices=indices, terms=terms, fitted=fitted)]
    scores_used = []
    failed_references = []
    term_counts = [len(terms)]
    name = "IVR" if random_additions is None else "Random addition"
    for step in range(N_FINAL - N_INITIAL):
        if random_additions is None:
            weights, failed = trajectory_weights(
                references, time, history, terms,
                adaptive.predict_coefficients(fitted, references)
            )
            scores = ivr_scores(fitted, inputs[pool], references[~failed], weights[~failed])
            position = int(np.argmax(scores))
            index = pool[position]
            pool = np.delete(pool, position)
            scores_used.append(scores[position])
            failed_references.append(int(failed.sum()))
        else:
            index = random_additions[step]
        indices = np.r_[indices, index]
        if (step + 1) % UPDATE_INTERVAL == 0 or len(indices) == N_FINAL:
            terms, coefficients, fitted = select_and_fit(
                inputs[indices], responses[:, indices], time, indices, previous_terms=terms
            )
        else:
            new_column = adaptive.fit_one_trajectory(index, inputs, responses, time, terms)
            coefficients = np.column_stack((coefficients, new_column))
            fitted = adaptive.fit_gp(
                inputs[indices], coefficients, fitted["input_mean"], fitted["input_std"]
            )
        term_counts.append(len(terms))
        if len(indices) in CHECKPOINTS:
            checkpoints.append(dict(indices=indices, terms=terms, fitted=fitted))
        print(f"{name}: N={len(indices)}, added={index}, terms={len(terms)}", flush=True)
    return checkpoints, scores_used, failed_references, term_counts


def run_seed(seed, inputs, responses, time, state, rk4_step, training_pool, validation_ids):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    initial_ids = streams[0].choice(training_pool, N_INITIAL, replace=False)
    pool = np.setdiff1d(training_pool, initial_ids)
    random_additions = streams[1].choice(pool, N_FINAL - N_INITIAL, replace=False)
    # Preserve the reference stream used in the previous seed-1 experiment.
    reference_ids = streams[3].choice(training_pool, N_REFERENCE, replace=False)
    references = inputs[reference_ids]
    history = initial_y2_history(references, time, state, adaptive.narx.MAX_LAG, rk4_step)
    initial = (initial_ids, *select_and_fit(
        inputs[initial_ids], responses[:, initial_ids], time, initial_ids
    ))
    ivr, scores, failed_refs, ivr_counts = enrich(
        initial, inputs, responses, time, pool, references=references, history=history
    )
    random_added, _, _, random_counts = enrich(
        initial, inputs, responses, time, pool, random_additions=random_additions
    )
    # The evaluator receives validation-only arrays, with no local training rows.
    # Reuse the identical initial model prediction for both methods.
    models = [dict(model, indices=np.empty(0, dtype=int))
              for model in ivr + random_added[1:]]
    rmse, common, _, failed = evaluate(
        models, inputs[validation_ids], responses[:, validation_ids], time, state
    )
    positions = np.arange(len(CHECKPOINTS))
    rows = np.stack((positions, np.r_[0, positions[1:] + len(CHECKPOINTS) - 1]))
    rmse = rmse[rows]
    failed_counts = np.count_nonzero(failed, axis=1)[rows]
    np.savez_compressed(
        OUTPUT / f"seed_{seed}.npz", time=time, labels=LABELS, rmse=rmse,
        sample_counts=CHECKPOINTS, validation_indices=validation_ids,
        common_finite_mask=common,
        initial_indices=initial_ids, ivr_indices=ivr[-1]["indices"],
        random_added_indices=random_added[-1]["indices"],
        reference_indices=reference_ids, ivr_scores=scores, ivr_failed_references=failed_refs,
        ivr_term_counts=ivr_counts, random_term_counts=random_counts,
        common_count=common.sum(), held_out_count=len(validation_ids), failed=failed_counts,
        update_interval=UPDATE_INTERVAL,
    )
    return rmse, common.sum(), failed_counts


def plot(curves, title, filename, labels=LABELS):
    fig, ax = plt.subplots(figsize=(10, 6))
    for label, curve in zip(labels, curves):
        ax.plot(CHECKPOINTS, curve, marker="o", label=label)
    ax.set(title=title, xlabel="Number of training RK4 trajectories",
           ylabel="Time-averaged y2 RMSE (m)", xticks=CHECKPOINTS)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=160)


def plot_reference_comparison(seed_rmse, time, validation_ids, common_counts):
    with np.load(BASELINE_128, allow_pickle=False) as baseline:
        for key, expected in (
            ("seeds", SEEDS), ("sample_counts", CHECKPOINTS), ("time", time),
            ("validation_indices", validation_ids), ("labels", LABELS),
        ):
            if not np.array_equal(baseline[key], expected):
                raise ValueError(f"128-reference comparison has different {key}: {BASELINE_128}")
        baseline_ivr = baseline["seed_rmse"][:, 0]
        baseline_full = np.all(baseline["common_counts"] == len(validation_ids))
    curves = np.stack((baseline_ivr.mean(axis=(0, 2)), seed_rmse[:, 0].mean(axis=(0, 2))))
    title = f"IVR reference point comparison across seeds {SEEDS[0]}–{SEEDS[-1]}"
    if not baseline_full or not np.all(np.asarray(common_counts) == len(validation_ids)):
        title += "\nRMSE uses each run's common finite validation trajectories"
    plot(curves, title, f"ivr_ref_128_vs_{N_REFERENCE}.png",
         labels=("IVR: 128 reference points", f"IVR: {N_REFERENCE} reference points"))


@threadpool_limits.wrap(limits=2, user_api="blas")
def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with np.load(adaptive.narx.DATA_PATH, allow_pickle=False) as data:
        inputs, responses = data["samples"][:100_000], data["y2_all"][:, :100_000]
        time, state = data["time"], data["initial_state"]
    if len(inputs) != 100_000 or responses.shape != (len(time), len(inputs)):
        raise ValueError("Expected 100,000 stored quarter-car inputs and paired y2 trajectories.")
    rk4_step = load_rk4_step()
    validation_ids = np.sort(np.random.default_rng(VALIDATION_SEED).choice(
        len(inputs), N_VALIDATION, replace=False
    ))
    training_pool = np.setdiff1d(np.arange(len(inputs)), validation_ids)
    curves = []
    failure_counts = []
    common_counts = []
    for seed in SEEDS:
        print(f"Seed {seed}", flush=True)
        rmse, common, failed = run_seed(
            seed, inputs, responses, time, state, rk4_step, training_pool, validation_ids
        )
        curves.append(rmse)
        failure_counts.append(failed)
        common_counts.append(common)
        plot(rmse.mean(axis=-1), f"Seed {seed}: common finite validation {common:,}/{N_VALIDATION:,}",
             f"seed_{seed}_learning_curve.png")
        for size, values, failures in zip(CHECKPOINTS, rmse.mean(axis=-1).T, failed.T):
            print(f"Seed {seed}, N={size}: time-mean RMSE={values}, nonfinite={failures}", flush=True)
    seed_rmse = np.stack(curves)
    mean = seed_rmse.mean(axis=0)
    np.savez_compressed(OUTPUT / "all_seed_rmse.npz", seeds=SEEDS, time=time,
                        labels=LABELS, sample_counts=CHECKPOINTS, validation_indices=validation_ids,
                        seed_rmse=seed_rmse, mean_rmse=mean, failed=failure_counts,
                        common_counts=common_counts)
    plot(mean.mean(axis=-1), f"Mean learning curve over {len(SEEDS)} seeds (IVR: {N_REFERENCE} reference points)",
         "mean_learning_curve.png")
    if N_REFERENCE != 128 and BASELINE_128.exists():
        plot_reference_comparison(seed_rmse, time, validation_ids, common_counts)
    elif N_REFERENCE != 128:
        print(f"Saved 128-reference result not found: {BASELINE_128}")
    plt.show()


if __name__ == "__main__":
    main()
