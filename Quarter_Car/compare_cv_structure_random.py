"""Five-seed comparison: CV-Voronoi 20->50, structure-adaptive 20->50, random 50."""
from contextlib import redirect_stdout, redirect_stderr
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import StringIO
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

import compare_kriging_adaptive as adaptive
import cv_voronoi_kriging_narx as cv
from quarter_car_prediction import initial_y2_history, load_rk4_step, recursive_batch


SEEDS = (1, 2, 3, 4, 5)
N_INITIAL = 20
N_FINAL = 50
N_POPULATION = 100_000
STRUCTURE_UPDATE_INTERVAL = 5
MAX_WORKERS = 4
BATCH_SIZE = 2000
OUTPUT = Path(__file__).resolve().parent / "results" / "cv_structure_random_20_to_50"
LABELS = ["CV-Voronoi 20 to 50", "Structure adaptive 20 to 50", "Random 50"]


def restore_cv_model(path, initial_ids):
    with np.load(path, allow_pickle=False) as saved:
        ids = saved["training_indices"]
        if not np.array_equal(ids[:N_INITIAL], initial_ids):
            raise ValueError(f"Checkpoint initial samples differ: {path}")
        gps = [
            {"mean": saved["gp_means"][j],
             "length_scale": saved["gp_length_scales"][j],
             "signal_variance": saved["gp_signal_variances"][j],
             "jitter": saved["gp_jitters"][j],
             "cholesky": saved["gp_cholesky"][j], "alpha": saved["gp_alpha"][j]}
            for j in range(len(saved["gp_means"]))
        ]
        fitted = dict(models=gps, scaled_inputs=saved["scaled_inputs"],
                      input_mean=saved["input_mean"], input_std=saved["input_std"])
        return saved["terms"], saved["coefficients"], fitted, ids


def select_and_fit(inputs, responses, time, indices, previous_terms=None):
    with redirect_stdout(StringIO()):
        return adaptive.train_baseline(
            inputs, responses, time, indices, previous_terms=previous_terms)


def cv_enrichment(initial, inputs, responses, time, initial_state, candidate_pool, output):
    terms, coefficients, fitted = initial["terms"], initial["coefficients"], initial["fitted"]
    indices = initial["indices"].copy()
    origin = inputs.min(axis=0)
    span = inputs.max(axis=0) - origin
    span[span == 0] = 1.
    pool = candidate_pool.copy()
    checkpoints = list(output.glob("model_N*.npz"))
    if checkpoints:
        latest = max(checkpoints, key=lambda p: int(p.stem.split("N")[-1]))
        terms, coefficients, fitted, indices = restore_cv_model(latest, indices)
        pool = np.setdiff1d(candidate_pool, indices)
        print(f"Resuming CV-Voronoi from N={len(indices)}", flush=True)
    for iteration in range(len(indices) - N_INITIAL, N_FINAL - N_INITIAL):
        x = inputs[indices]
        y = responses[:, indices]
        u = x[:, 5] * np.sin(time[:, None] * x[:, 6])
        loo = cv.calculate_loo_rmse(x, y, u, terms, coefficients)
        # Full population candidate pool, with all used training points removed.
        partition = cv.assign_voronoi_candidates(inputs, indices, origin, span)
        if not np.array_equal(partition["candidate_indices"], pool):
            raise RuntimeError("CV candidate pool no longer matches the unused population.")
        selected = cv.choose_cv_voronoi_point(loo, partition)
        index = selected["candidate_index"]
        selected["center_training_index"] = int(indices[selected["center_training_position"]])
        old_indices = indices.copy()
        indices = np.r_[indices, index]
        pool = pool[pool != index]
        terms, coefficients, fitted = select_and_fit(
            inputs[indices], responses[:, indices], time, indices, previous_terms=terms)
        np.savez_compressed(output / f"selection_{iteration + 1:02d}.npz",
                 training_indices_before=old_indices, loo_rmse=loo,
                 cell_counts=partition["voronoi_cell_counts"], **selected)
        cv.save_model(output / f"model_N{len(indices)}.npz", {
            "time": time, "initial_state": initial_state, "terms": terms,
            "coefficients": coefficients, "fitted": fitted, "training_indices": indices,
            "samples_train": inputs[indices], "y_train": responses[:, indices],
            "u_train": inputs[indices, 5] * np.sin(time[:, None] * inputs[indices, 6]),
            "distance_origin": origin, "distance_scale": span,
        })
        print(f"CV-Voronoi: N={len(indices)}/{N_FINAL}; added={index}; terms={len(terms)}", flush=True)
    return {"terms": terms, "fitted": fitted, "indices": indices}


def evaluate(models, inputs, responses, time, initial_state):
    held_out = np.ones(len(inputs), dtype=bool)
    for model in models:
        held_out[model["indices"]] = False
    common = np.zeros(len(inputs), dtype=bool)
    failed_masks = np.zeros((len(models), len(inputs)), dtype=bool)
    norms = np.zeros((len(models), len(time)))
    rk4_step = load_rk4_step()
    for first in range(0, len(inputs), BATCH_SIZE):
        end = min(first + BATCH_SIZE, len(inputs))
        batch = inputs[first:end]
        history = initial_y2_history(batch, time, initial_state, adaptive.narx.MAX_LAG, rk4_step)
        actual = responses[:, first:end]
        keep = held_out[first:end] & np.isfinite(actual).all(axis=0)
        predictions = []
        for j, model in enumerate(models):
            a = adaptive.predict_coefficients(model["fitted"], batch)
            prediction, failed = recursive_batch(
                batch, time, history, model["terms"], a, adaptive.narx.MAX_LAG)
            failed_masks[j, first:end] = failed
            keep &= ~failed
            predictions.append(prediction)
        common[first:end] = keep
        with np.errstate(over="ignore", invalid="ignore"):
            for j, prediction in enumerate(predictions):
                difference = prediction[:, keep] - actual[:, keep]
                norms[j] = np.hypot(norms[j], np.hypot.reduce(abs(difference), axis=1))
        if end % 20000 == 0 or end == len(inputs):
            print(f"Population evaluation: {end:,}/{len(inputs):,}", flush=True)
    if not common.any():
        raise RuntimeError("No common finite held-out trajectories.")
    return norms / np.sqrt(common.sum()), common, held_out, failed_masks


def plot_curves(time, curves, title, path, footer):
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for label, curve, style in zip(LABELS, curves, ("-", "-.", "--")):
        ax.plot(time, curve, label=label, linestyle=style)
    ax.set(title=title, xlabel="Time (s)", ylabel="y2 RMSE (m)")
    ax.grid(alpha=.3)
    ax.legend()
    fig.text(.5, .015, footer, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .045, 1, 1))
    fig.savefig(path, dpi=180)


@threadpool_limits.wrap(limits=1, user_api="blas")
def run_seed(seed, inputs, responses, time, initial_state):
    cv.SEED = seed
    output = OUTPUT / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    streams = np.random.SeedSequence(seed).spawn(2)
    initial_ids = np.random.default_rng(streams[0]).choice(len(inputs), N_INITIAL, replace=False)
    random_ids = np.random.default_rng(streams[1]).choice(len(inputs), N_FINAL, replace=False)
    pool = np.setdiff1d(np.arange(len(inputs)), initial_ids)
    initial_terms, initial_a, initial_gp = select_and_fit(
        inputs[initial_ids], responses[:, initial_ids], time, initial_ids)
    initial = dict(terms=initial_terms, coefficients=initial_a, fitted=initial_gp, indices=initial_ids)
    print(f"Seed {seed}: common initial NARX has {len(initial_terms)} terms", flush=True)
    cv_output = output / "cv_voronoi"
    cv_output.mkdir(exist_ok=True)
    cv_model = cv_enrichment(initial, inputs, responses, time, initial_state, pool, cv_output)

    # Reuse the existing structure-adaptive implementation with process-local settings.
    adaptive.N_INITIAL = N_INITIAL
    adaptive.N_FINAL = N_FINAL
    adaptive.STRUCTURE_UPDATE_INTERVAL = STRUCTURE_UPDATE_INTERVAL
    terms, fitted, added = adaptive.enrich_adaptively(
        inputs[initial_ids], responses[:, initial_ids], initial_terms, initial_a, initial_gp,
        pool, inputs, responses, time, True, output / "structure_adaptive", seed)
    structure_model = dict(terms=terms, fitted=fitted, indices=np.r_[initial_ids, added])
    random_terms, _, random_gp = select_and_fit(
        inputs[random_ids], responses[:, random_ids], time, random_ids)
    random_model = dict(terms=random_terms, fitted=random_gp, indices=random_ids)
    models = [cv_model, structure_model, random_model]
    rmse, common, held_out, failed = evaluate(models, inputs, responses, time, initial_state)
    failed_counts = np.count_nonzero(failed & held_out[None, :], axis=1)
    np.savez_compressed(output / "comparison_statistics.npz", seed=seed, time=time, labels=LABELS,
             time_rmse=rmse, initial_indices=initial_ids, random_indices=random_ids,
             cv_indices=cv_model["indices"], structure_indices=structure_model["indices"],
             cv_terms=cv_model["terms"], structure_terms=structure_model["terms"],
             random_terms=random_terms, held_out_mask=held_out,
             common_finite_mask=common, failed_masks=failed,
             structure_update_interval=STRUCTURE_UPDATE_INTERVAL,
             candidate_pool_size=len(pool), initial_sampling="random",
             sensitivity_start_time=adaptive.SENSITIVITY_START_TIME,
             pdf_exponent=adaptive.PDF_EXPONENT)
    print(f"Seed {seed}: time-average RMSE={rmse.mean(axis=1)}; "
          f"10s RMSE={rmse[:, -1]}; nonfinite held-out={failed_counts}", flush=True)
    plot_curves(time, rmse, f"Seed {seed}: common finite held-out {common.sum():,}/{held_out.sum():,}",
                output / "time_rmse.png", "Nonfinite held-out: " + "; ".join(
                    f"{label}: {n}" for label, n in zip(LABELS, failed_counts)))
    return rmse


def run_seed_worker(seed):
    """Each seed owns its output directory and log; workers never open GUI windows."""
    plt.switch_backend("Agg")
    output = OUTPUT / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.log").open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            with np.load(adaptive.narx.DATA_PATH, allow_pickle=False) as data:
                inputs = data["samples"][:N_POPULATION]
                responses = data["y2_all"][:, :N_POPULATION]
                time = data["time"]
                state = data["initial_state"]
            if len(inputs) != N_POPULATION:
                raise ValueError("Require the stored 100,000-input reference population.")
            start = perf_counter()
            curve = run_seed(seed, inputs, responses, time, state)
            print(f"Seed {seed} completed in {perf_counter() - start:.1f} s", flush=True)
            plt.close("all")
    return seed, curve


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with np.load(adaptive.narx.DATA_PATH, allow_pickle=False) as data:
        time = data["time"]
    results = {}
    pending = []
    for seed in SEEDS:
        path = OUTPUT / f"seed_{seed}" / "comparison_statistics.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if (not np.array_equal(saved["time"], time)
                        or not np.array_equal(saved["labels"], LABELS)):
                    raise ValueError(f"Incompatible cached seed result: {path}")
                curve = saved["time_rmse"]
            results[seed] = curve
        else:
            pending.append(seed)
    if pending:
        with ProcessPoolExecutor(max_workers=min(MAX_WORKERS, len(pending))) as executor:
            futures = {executor.submit(run_seed_worker, seed): seed for seed in pending}
            for future in as_completed(futures):
                seed, curve = future.result()
                results[seed] = curve
                print(f"Completed seed {seed}; final RMSE={curve[:, -1]}", flush=True)
    for seed in SEEDS:
        with np.load(OUTPUT / f"seed_{seed}" / "comparison_statistics.npz") as saved:
            n_common = int(saved["common_finite_mask"].sum())
            n_held = int(saved["held_out_mask"].sum())
        plot_curves(time, results[seed], f"Seed {seed}: common finite held-out {n_common:,}/{n_held:,}",
                    OUTPUT / f"seed_{seed}" / "time_rmse.png", "Saved paired RK4 comparison")
    all_curves = np.stack([results[seed] for seed in SEEDS])
    mean = np.mean(all_curves, axis=0)
    np.savez_compressed(OUTPUT / "all_seed_rmse.npz", seeds=SEEDS, time=time, labels=LABELS,
             seed_rmse=all_curves, mean_rmse=mean)
    plot_curves(time, mean, "Mean time-dependent RMSE across seeds 1-5",
                OUTPUT / "mean_time_rmse.png", "Equal-weight mean of five seed RMSE curves")
    print("Five-seed time-average RMSE:", mean.mean(axis=1), flush=True)
    print("Five-seed 10s RMSE:", mean[:, -1], flush=True)
    plt.show()


if __name__ == "__main__":
    main()
