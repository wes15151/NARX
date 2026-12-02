"""Overlay independent LHS designs on the saved IVR and random learning curves."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from compare_cv_structure_random import adaptive, evaluate, select_and_fit
from quarter_car_prediction import initial_y2_history, load_rk4_step


SOURCE = (Path(__file__).resolve().parent / "results"
          / "ivr_random_learning_curves_50_to_100" / "all_seed_rmse.npz")
OUTPUT = SOURCE.parent / "lhs_comparison"


def train_lhs(seed, sample_counts, time, state, rk4_step):
    models = []
    designs = {}
    for count in sample_counts:
        # Each size has its own Latin hypercube and training fit.
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(count)]))
        inputs = adaptive.lhs_inputs(int(count), rng)
        responses = initial_y2_history(inputs, time, state, len(time), rk4_step)
        if not np.isfinite(responses).all():
            raise RuntimeError(f"Nonfinite RK4 training response at seed {seed}, N={count}.")
        terms, _, fitted = select_and_fit(inputs, responses, time, np.arange(count))
        # LHS training rows are generated independently of the validation arrays.
        models.append(dict(terms=terms, fitted=fitted, indices=np.empty(0, dtype=int)))
        designs[f"lhs_inputs_{count}"] = inputs
        designs[f"narx_terms_{count}"] = terms
        print(f"LHS seed {seed}, N={count}: {len(terms)} NARX terms", flush=True)
    return models, designs


@threadpool_limits.wrap(limits=2, user_api="blas")
def main():
    with np.load(SOURCE, allow_pickle=False) as saved:
        seeds = saved["seeds"]
        time = saved["time"]
        counts = saved["sample_counts"]
        validation_ids = saved["validation_indices"]
        baseline_rmse = saved["seed_rmse"]
        baseline_labels = saved["labels"]
        baseline_counts = saved["common_counts"]
    if not np.all(baseline_counts == len(validation_ids)):
        raise ValueError("The saved curves must cover the complete validation set.")
    with np.load(adaptive.narx.DATA_PATH, allow_pickle=False) as data:
        if not np.array_equal(time, data["time"]):
            raise ValueError("Stored curve times do not match the RK4 data.")
        validation_inputs = data["samples"][validation_ids]
        validation_y = data["y2_all"][:, validation_ids]
        state = data["initial_state"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rk4_step = load_rk4_step()
    lhs_curves = []
    excluded_counts = []
    for seed in seeds:
        models, designs = train_lhs(seed, counts, time, state, rk4_step)
        rmse, common, _, failed = evaluate(
            models, validation_inputs, validation_y, time, state
        )
        failed_counts = failed.sum(axis=1)
        excluded = len(common) - int(common.sum())
        excluded_counts.append(excluded)
        lhs_curves.append(rmse)
        np.savez_compressed(
            OUTPUT / f"lhs_seed_{seed}.npz", seed=seed, sample_counts=counts, time=time,
            validation_indices=validation_ids, lhs_rmse=rmse, failed_counts=failed_counts,
            common_finite_mask=common, **designs,
        )
        for count, value, failures in zip(counts, rmse.mean(axis=-1), failed_counts):
            print(f"LHS seed {seed}, N={count}: mean RMSE={value:.6g} m, "
                  f"nonfinite={failures}, common finite={common.sum()}/{len(common)}", flush=True)
    seed_rmse = np.concatenate((baseline_rmse, np.stack(lhs_curves)[:, None]), axis=1)
    labels = [*baseline_labels, "Independent LHS at each size"]
    learning_curves = seed_rmse.mean(axis=(0, 3))
    np.savez_compressed(
        OUTPUT / "comparison_rmse.npz", seeds=seeds, sample_counts=counts, time=time,
        labels=labels, seed_rmse=seed_rmse, mean_learning_curves=learning_curves,
        validation_indices=validation_ids, lhs_excluded_counts=excluded_counts,
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    for label, curve in zip(labels, learning_curves):
        ax.plot(counts, curve, marker="o", label=label)
    ax.set(title=f"Mean learning curve over {len(seeds)} seeds",
           xlabel="Number of training RK4 trajectories",
           ylabel="Time-averaged y2 RMSE (m)", xticks=counts)
    ax.legend()
    ax.grid(alpha=0.3)
    if any(excluded_counts):
        fig.text(
            0.5, 0.02,
            f"LHS uses common finite trajectories only (up to {max(excluded_counts):,} "
            "excluded per seed). IVR and Random use the full validation set.",
            ha="center", fontsize=8,
        )
        fig.tight_layout(rect=(0, 0.045, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(OUTPUT / "mean_learning_curve_with_lhs.png", dpi=160)
    plt.show()


if __name__ == "__main__":
    main()
