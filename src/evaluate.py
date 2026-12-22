"""Evaluation of trained runs, and the two non-ML baselines.

Subcommands:
    python src/evaluate.py summary --json_path ... --npz_glob ... --output_csv ... [--target_stats ...]
        Turns an OmniLearned run's training_.json and test predictions into a loss_history.csv and diagnostic plots.
    python src/evaluate.py bootstrap --run_dir <run dir>
        Computes the bootstrap error bar of one run's shared-test MSE (bootstrap.csv).
    python src/evaluate.py cosmo-r2 --run_dir <run dir>
        Computes the test R^2 of Omega_m and sigma_8, and their bootstrap stds, of one CosmoBench run (cosmo_r2.csv).
    python src/evaluate.py eigen-baseline --input_raw ... --output_dir ...
        Fits the PCA-eigenvalue regression baseline.
    python src/evaluate.py average --dataset_size N
        Computes the mean-prediction baseline.
    python src/evaluate.py count-params [--inspect PATH [PATH]]
        Prints the parameter count of every model family.

Other modules import load_predictions and bootstrap_mse from here.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from utils import (BOOTSTRAP_CSV, DEFAULT_TASK, EVAL_DATASET_SIZE, REPO_ROOT, SHARED_TEST_CSV, TARGET_STATS_NPZ, TASKS,
                   VALID_DATASET_SIZES, get_dataset_dir, get_processed_dir, get_processed_dir_of_run, get_results_dir,
                   get_run_dir, get_shared_test_dir, get_target_stats_path, load_target_stats, load_targets,
                   shared_test_dirname, shared_test_file, split_bounds, split_file, sqrt_eigenvalues, target_stats)


# ---------------------------------------------------------------------------
# summary: an OmniLearned run's loss_history.csv and plots
# ---------------------------------------------------------------------------

def _parse_refs(raw_refs):
    """Parses each --ref 'LABEL:V1,V2,...' into a (label, [floats]) tuple, skipping malformed ones with a warning."""
    parsed = []
    for raw in raw_refs:
        if ":" not in raw:
            print(f"Warning: --ref {raw!r} missing ':', skipping")
            continue
        label, val_str = raw.split(":", 1)
        try:
            values = [float(v) for v in val_str.split(",") if v.strip()]
        except ValueError:
            print(f"Warning: --ref {raw!r} has non-numeric values, skipping")
            continue
        if not values:
            print(f"Warning: --ref {raw!r} has no values, skipping")
            continue
        parsed.append((label.strip(), values))
    return parsed


def summary(args):
    """Reads an OmniLearned run's training log and test predictions, then writes the CSV and the plots.

    The OmniLearned runners call it after training; Test_Loss is filled in only at the best-val epoch.

    Returns nothing; writes --output_csv and, next to it, loss_curve.png, r2_curve.png, mse_per_target.png, true_vs_pred.png and ratio.png (each only if its data exists).

    `args`: the summary subcommand's namespace.
    """
    # Import here, not at the top: plotting imports load_predictions from this module.
    from plotting import (plot_loss_curve, plot_mse_per_target, plot_r2_curve, plot_ratio_combined,
                          plot_true_vs_pred_combined)

    print(f"\nProcessing data for: {args.output_csv}")

    # The output dir, e.g. ./run_0/results/.
    out_dir = os.path.dirname(args.output_csv)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # --- 1. Read JSON ---
    train_losses, val_losses = [], []
    best_epoch = -1
    train_ptt = val_ptt = None
    train_r2_ptt = val_r2_ptt = None
    n_targets = 0
    if os.path.exists(args.json_path):
        try:
            with open(args.json_path, "r") as f:
                data = json.load(f)
            train_losses = data.get("train_loss", [])
            val_losses = data.get("val_loss", [])
            if len(val_losses) > 0:
                best_epoch = np.argmin(val_losses) + 1
            # Per-target fields; older training_.json files lack them, and then they are skipped.
            tptt = data.get("train_loss_per_target")
            vptt = data.get("val_loss_per_target")
            tvar = data.get("train_label_var")
            vvar = data.get("val_label_var")
            if tptt and vptt and tvar and vvar:
                train_ptt = np.asarray(tptt, dtype=float)     # [n_ep, C]
                val_ptt   = np.asarray(vptt, dtype=float)     # [n_ep, C]
                # training_.json files from before the 1-target fix may store per_target as a 1-D list when C == 1, so (n_ep,) is promoted to (n_ep, 1).
                if train_ptt.ndim == 1:
                    train_ptt = train_ptt.reshape(-1, 1)
                if val_ptt.ndim == 1:
                    val_ptt = val_ptt.reshape(-1, 1)
                train_var = np.asarray(tvar, dtype=float)     # [C]
                val_var   = np.asarray(vvar, dtype=float)     # [C]
                n_targets = train_ptt.shape[1]
                train_r2_ptt = 1.0 - train_ptt / train_var    # [n_ep, C]
                val_r2_ptt   = 1.0 - val_ptt   / val_var
        except Exception as e:
            print(f"JSON error: {e}")

    target_mean, target_std = 0.0, 1.0
    if args.target_stats:
        target_mean, target_std = load_target_stats(args.target_stats)
        print(f"Target stats: mean {target_mean:.6f}, std {target_std:.6f} (from {args.target_stats})")
        train_losses = [v * target_std ** 2 for v in train_losses]
        val_losses = [v * target_std ** 2 for v in val_losses]
        if train_ptt is not None:
            train_ptt = train_ptt * target_std ** 2
            val_ptt = val_ptt * target_std ** 2

    # --- 2. Calculate Test metric from NPZ file(s) ---
    # Every DDP rank writes its own npz, so all matches are concatenated; rank 0 alone would hold only part of the test set (500 of 2,000 rows on 4 ranks).
    test_loss = np.nan
    predictions, targets = None, None
    npz_files = sorted(glob.glob(args.npz_glob))
    if npz_files:
        try:
            preds_list, targets_list = [], []
            for f in npz_files:
                d = np.load(f)
                preds_list.append(d["prediction"])
                targets_list.append(d["pid"])
            predictions = np.concatenate(preds_list, axis=0) * target_std + target_mean
            targets = np.concatenate(targets_list, axis=0) * target_std + target_mean

            if predictions.ndim == 1:
                predictions = predictions.reshape(-1, 1)
            if targets.ndim == 1:
                targets = targets.reshape(-1, 1)
            test_loss = float(mean_squared_error(targets.flatten(), predictions.flatten()))
        except Exception as e:
            print(f"NPZ error: {e}")

    # --- 3. Generate csv data ---
    rows = []
    num_epochs = max(len(train_losses), len(val_losses))
    for i in range(num_epochs):
        ep = i + 1
        row = {
            "Epoch": ep,
            "Train_Loss": train_losses[i] if i < len(train_losses) else np.nan,
            "Val_Loss": val_losses[i] if i < len(val_losses) else np.nan,
            "Test_Loss": test_loss if ep == best_epoch else np.nan
        }
        if n_targets > 0 and i < len(train_ptt):
            for t in range(n_targets):
                row[f"Train_MSE_target_{t}"] = train_ptt[i, t]
                row[f"Val_MSE_target_{t}"]   = val_ptt[i, t]
                row[f"Train_R2_target_{t}"]  = train_r2_ptt[i, t]
                row[f"Val_R2_target_{t}"]    = val_r2_ptt[i, t]
        rows.append(row)

    columns = ["Epoch", "Train_Loss", "Val_Loss", "Test_Loss"]
    if n_targets > 0:
        columns += [f"Train_MSE_target_{t}" for t in range(n_targets)]
        columns += [f"Val_MSE_target_{t}"   for t in range(n_targets)]
        columns += [f"Train_R2_target_{t}"  for t in range(n_targets)]
        columns += [f"Val_R2_target_{t}"    for t in range(n_targets)]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    print(f"Saved CSV: {args.output_csv}")

    # --- 4. Generate Figures ---
    if len(train_losses) > 0 and len(val_losses) > 0:
        plot_loss_curve(train_losses, val_losses, best_epoch, test_loss, os.path.join(out_dir, "loss_curve.png"))
        print("Saved Plot: loss_curve.png")

    if n_targets > 0:
        refs = _parse_refs(args.ref)
        plot_r2_curve(val_r2_ptt, best_epoch, os.path.join(out_dir, "r2_curve.png"), refs=refs)
        print("Saved Plot: r2_curve.png")
        plot_mse_per_target(train_ptt, val_ptt, best_epoch, os.path.join(out_dir, "mse_per_target.png"))
        print("Saved Plot: mse_per_target.png")

    if predictions is not None and targets is not None:
        plot_true_vs_pred_combined(targets, predictions, best_epoch, test_loss, os.path.join(out_dir, "true_vs_pred.png"))
        plot_ratio_combined(targets, predictions, best_epoch, test_loss, os.path.join(out_dir, "ratio.png"))
        print("Saved Plots: true_vs_pred.png, ratio.png")


# ---------------------------------------------------------------------------
# bootstrap: the error bar of a run's shared-test MSE
# ---------------------------------------------------------------------------

def bootstrap_mse(predictions, targets, n_boot, seed):
    """Resamples the test samples with replacement n_boot times and computes the MSE of each resample.

    Returns an array of n_boot MSEs, computed like the summary subcommand's Test MSE (mean_squared_error on flattened arrays) so the two compare.

    `predictions`, `targets`: arrays with one row per test sample, in the same units.
    `n_boot`: the number of resamples.
    `seed`: the RNG seed.
    """
    rng = np.random.default_rng(seed)
    n_test = predictions.shape[0]
    boot_mses = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_test, size=n_test)
        boot_mses[b] = mean_squared_error(targets[idx].flatten(), predictions[idx].flatten())
    return boot_mses


def load_predictions(run_dir, eval_dataset_size, target_stats_path):
    """Loads one run's shared-test predictions and true targets.

    Returns (prediction, truth), 1-D arrays in raw target units, or None if the run has no shared-test predictions yet.

    `run_dir`: the run_<idx> dir.
    `eval_dataset_size`: the size whose test split is the shared test set (10000).
    `target_stats_path`: the run's own size's target_stats.npz.
    """
    shared_dir = os.path.join(str(run_dir), shared_test_dirname(eval_dataset_size))
    omni_path = os.path.join(shared_dir, "outputs__streams_0.npz")
    generic_path = os.path.join(shared_dir, "predictions.npz")
    if os.path.exists(omni_path):
        d = np.load(omni_path)
        mean, std = load_target_stats(target_stats_path)
        return d["prediction"].reshape(-1) * std + mean, d["pid"].reshape(-1) * std + mean
    if os.path.exists(generic_path):
        d = np.load(generic_path)
        return d["prediction"].reshape(-1), d["pid"].reshape(-1)
    return None


def best_val_row(shared_dir):
    """Reads the best-val epoch that the shared-test evaluation scored.

    Returns (Epoch, Val_Loss) of the only row of shared_test<N>/loss_history.csv that has a Test_Loss; raises ValueError otherwise.

    `shared_dir`: the run's shared_test<N> dir, as a Path.
    """
    csv_path = shared_dir / SHARED_TEST_CSV
    # utf-8-sig strips the BOM that OmniLearned CSVs start with; round_trip parses the floats exactly, so the copied Val_Loss matches bit for bit.
    df = pd.read_csv(csv_path, encoding="utf-8-sig", float_precision="round_trip")
    scored = df[df["Test_Loss"].notna()]
    if len(scored) != 1:
        raise ValueError(f"Expected exactly one row with Test_Loss in {csv_path}, found {len(scored)}")
    return int(scored["Epoch"].iloc[0]), float(scored["Val_Loss"].iloc[0])


def bootstrap(args):
    """Computes the bootstrap error bar of each requested run's shared-test predictions, as OmniCosmos does (literature/2512.24422.pdf, Sec. IV: "bootstrapping the test data 1000 times with replacement").

    For each run it loads the shared-test predictions (OmniLearned, DeepSets or a non-ML baseline), computes the MSE, and resamples the 2,000 shared-test streams with replacement --n_boot times; the std of those MSEs is the error bar.
    The trained model stays fixed, so this needs no retraining and is not a cross-seed statistic (--run_idxs defaults to run_0 alone).

    Returns nothing; writes run_<idx>/shared_test<N>/bootstrap.csv, one row whose Epoch and Val_Loss are copied from the row of shared_test<N>/loss_history.csv that the shared-test evaluation scored (the run's best-val epoch). Runs without shared-test predictions are skipped.

    `args`: the bootstrap subcommand's namespace.
    """
    eval_ds = args.eval_dataset_size

    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
        idx = int(re.fullmatch(r"run_(\d+)", run_dir.name).group(1))
        runs = [(idx, run_dir, get_processed_dir_of_run(run_dir) / "streams" / TARGET_STATS_NPZ)]
    else:
        if args.dataset_size is None or args.target_model is None:
            raise SystemExit("Give --dataset_size and --target_model, or --run_dir")
        stats_path = get_target_stats_path(args.repo_root, args.target_columns, args.dataset_size, args.task)
        runs = [(idx, get_run_dir(args.repo_root, args.target_columns, args.dataset_size, args.target_model, idx, args.task),
                 stats_path) for idx in args.run_idxs]

    for idx, run_dir, stats_path in runs:
        loaded = load_predictions(run_dir, eval_ds, stats_path)
        if loaded is None:
            print(f"[skip] no shared-test predictions for {run_dir}")
            continue
        pred, true = loaded
        actual_mse = float(mean_squared_error(true, pred))
        boot_mses = bootstrap_mse(pred, true, args.n_boot, seed=args.seed + idx)
        bootstrap_std = float(np.std(boot_mses))

        shared_dir = run_dir / shared_test_dirname(eval_ds)
        best_epoch, best_val = best_val_row(shared_dir)
        out_path = shared_dir / BOOTSTRAP_CSV
        pd.DataFrame([{
            "Epoch": best_epoch,
            "Val_Loss": best_val,
            "Test_Loss": actual_mse,
            "Test_Loss_Bootstrap_Std": bootstrap_std,
        }]).to_csv(out_path, index=False)
        print(f"[{run_dir}] MSE={actual_mse:.4f}  bootstrap_std={bootstrap_std:.4f} "
              f"(n_boot={args.n_boot}, n_test={pred.shape[0]}) -> {out_path}")


# ---------------------------------------------------------------------------
# eigen-baseline: regression on the PCA eigenvalues of each stream
# ---------------------------------------------------------------------------

EIGEN_BASELINE_DOC = """Classical regression baseline using the PCA eigenvalues of each stream.

Fits the target (the raw file's pid, log10(M*) for prog_mass) as a function of the three eigenvalues (λ1 ≥ λ2 ≥ λ3) of each stream's spatial covariance matrix.
The fit is least squares on the train split (with polynomial features if --degree > 1), with the power_law variant by default; --variant auto fits both and keeps the one with the lower val MSE.
Two feature variants:

  linear   : features = [√λ1, √λ2, √λ3]  (linear in eigenvalue space)
  power_law: features = [log10(√λ1), log10(√λ2), log10(√λ3)]
             → equivalent to M* ∝ λ1^a · λ2^b · λ3^c

Output:
  {output_dir}/results/loss_history.csv   (same format as evaluate.py average)
  {output_dir}/results/fit_summary.txt    (variant, formula, all MSEs)
  with --eval_input_raw: the same two files plus predictions.npz in {output_dir}/shared_test<eval_dataset_size>/ instead of results/

Usage:
    python src/evaluate.py eigen-baseline \\
        --input_raw data/raw/streams/prog_mass_reg_dataset_10000.h5 \\
        --output_dir prog_mass_3d_x_y_z_10000/eigenvalue_regression/run_0

    # the linear variant, or whichever of the two has the lower val MSE:
    python src/evaluate.py eigen-baseline ... --variant linear
    python src/evaluate.py eigen-baseline ... --variant auto
"""


def _feature_names(variant: str) -> list:
    """The names of the three features of a variant, for the printed and saved formulas."""
    if variant == "power_law":
        return ["log10(√λ1)", "log10(√λ2)", "log10(√λ3)"]
    return ["√λ1", "√λ2", "√λ3"]


def _make_pipeline(degree: int) -> Pipeline:
    """Linear regression, after PolynomialFeatures if degree > 1."""
    steps = []
    if degree > 1:
        steps.append(("poly", PolynomialFeatures(degree=degree, include_bias=False)))
    steps.append(("lr", LinearRegression()))
    return Pipeline(steps)


def fit_variant(X_train, y_train, X_val, y_val, X_test, y_test,
                degree: int, label: str):
    """Fits one feature variant on the train split and scores it on all three splits.

    Returns (train_mse, val_mse, test_mse, coef, intercept, pipe), the MSEs in raw target units; also prints them and, for degree 1, the fitted formula.

    `X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test`: the features and targets of each split.
    `degree`: the polynomial degree of the features (1 = plain linear).
    `label`: 'linear' or 'power_law', for the printout.
    """
    pipe = _make_pipeline(degree)
    pipe.fit(X_train, y_train)

    train_mse = float(np.mean((pipe.predict(X_train) - y_train) ** 2))
    val_mse   = float(np.mean((pipe.predict(X_val)   - y_val)   ** 2))
    test_mse  = float(np.mean((pipe.predict(X_test)  - y_test)  ** 2))

    lr = pipe.named_steps["lr"]
    coef, intercept = lr.coef_, float(lr.intercept_)

    print(f"\n  [{label}]  train={train_mse:.6f}  val={val_mse:.6f}  test={test_mse:.6f}")
    if degree == 1:
        terms = "  +  ".join(f"{c:.4f}·{n}" for c, n in zip(coef, _feature_names(label)))
        print(f"  formula: log10(M*) = {terms}  +  {intercept:.4f}")

    return train_mse, val_mse, test_mse, coef, intercept, pipe


def _formula_str(variant: str, coef, intercept: float, degree: int) -> str:
    """The fitted formula for fit_summary.txt, e.g. 'log10(M*) = a·√λ1 + b·√λ2 + c·√λ3 + d'; for degree > 1 only the degree and the intercept."""
    if degree > 1:
        return f"polynomial degree={degree}, intercept={intercept:.4f}"
    terms = " + ".join(f"{c:.4f}·{n}" for c, n in zip(coef, _feature_names(variant)))
    return f"log10(M*) = {terms} + {intercept:.4f}"


def eigen_baseline(args):
    """Fits the eigenvalue baseline on --input_raw and writes its results (see EIGEN_BASELINE_DOC).

    Returns nothing; writes loss_history.csv and fit_summary.txt (plus predictions.npz with --eval_input_raw).

    `args`: the eigen-baseline subcommand's namespace.
    """
    h5_path = Path(args.input_raw)
    if not h5_path.exists():
        sys.exit(f"Error: {h5_path} not found.")

    # --- Load data ---
    print(f"Loading {h5_path} ...")
    with h5py.File(h5_path, "r") as f:
        cart_ds = f["Cartesian_data"][:]
        y       = f["pid"][:].ravel()    # the target, log10(M*/M_sun) for prog_mass

    train_end, val_end = split_bounds(len(y))

    # --- Extract eigenvalues ---
    sigmas = sqrt_eigenvalues(cart_ds, progress=True)    # (N, 3)

    # --- Split ---
    sig_tr, y_tr = sigmas[:train_end],        y[:train_end]
    sig_va, y_va = sigmas[train_end:val_end], y[train_end:val_end]
    sig_te, y_te = sigmas[val_end:],          y[val_end:]

    log_sig_tr = np.log10(np.maximum(sig_tr, 1e-9))
    log_sig_va = np.log10(np.maximum(sig_va, 1e-9))
    log_sig_te = np.log10(np.maximum(sig_te, 1e-9))

    # --- Average baseline for reference ---
    mean_train   = y_tr.mean()
    avg_test_mse = float(np.mean((y_te - mean_train) ** 2))
    print(f"\nAverage baseline  test MSE: {avg_test_mse:.6f}")

    # --- Fit variants ---
    r_lin = r_pow = None

    if args.variant in ("linear", "auto"):
        print("\n--- Linear features [√λ1, √λ2, √λ3] ---")
        r_lin = fit_variant(sig_tr, y_tr, sig_va, y_va, sig_te, y_te,
                            args.degree, "linear")

    if args.variant in ("power_law", "auto"):
        print("\n--- Power-law features [log10(√λ1), log10(√λ2), log10(√λ3)] ---")
        r_pow = fit_variant(log_sig_tr, y_tr, log_sig_va, y_va, log_sig_te, y_te,
                            args.degree, "power_law")

    # --- Select best ---
    if args.variant == "auto":
        if r_lin[1] <= r_pow[1]:
            best_variant, best = "linear", r_lin
        else:
            best_variant, best = "power_law", r_pow
    elif args.variant == "linear":
        best_variant, best = "linear", r_lin
    else:
        best_variant, best = "power_law", r_pow

    train_mse, val_mse, test_mse, coef, intercept, pipe = best

    # --- Optional: score the already-selected (best-val) variant on a shared test set instead of --input_raw's own. ---
    # The variant and its coefficients stay as fitted above; only the reported test MSE (and the average baseline's) changes.
    out_dir = Path(args.output_dir) / "results"
    if args.eval_input_raw:
        if args.eval_dataset_size is None:
            sys.exit("Error: --eval_dataset_size is required with --eval_input_raw")
        eval_path = Path(args.eval_input_raw)
        if not eval_path.exists():
            sys.exit(f"Error: {eval_path} not found.")
        with h5py.File(eval_path, "r") as f:
            eval_val_end = split_bounds(f["pid"].shape[0])[1]
            eval_cart = f["Cartesian_data"][eval_val_end:]
            eval_y = f["pid"][eval_val_end:].ravel()
        print(f"\nExtracting eigenvalues for shared test set ({eval_path}, {eval_cart.shape[0]} streams)...")
        eval_sigmas = sqrt_eigenvalues(eval_cart, progress=True)
        eval_X = (np.log10(np.maximum(eval_sigmas, 1e-9)) if best_variant == "power_law"
                  else eval_sigmas)
        eval_pred = pipe.predict(eval_X)
        test_mse = float(np.mean((eval_pred - eval_y) ** 2))
        avg_test_mse = float(np.mean((eval_y - mean_train) ** 2))
        out_dir = Path(args.output_dir) / f"shared_test{args.eval_dataset_size}"

    improvement = (avg_test_mse - test_mse) / avg_test_mse * 100

    print(f"\n==> Saved variant: {best_variant}")
    print(f"    train={train_mse:.6f}  val={val_mse:.6f}  test={test_mse:.6f}")
    print(f"    vs average baseline: {avg_test_mse:.6f}  (improvement: {improvement:.1f}%)")

    # --- Save results ---
    out_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "Epoch":      [1],
        "Train_Loss": [train_mse],
        "Val_Loss":   [val_mse],
        "Test_Loss":  [test_mse],
    }).to_csv(out_dir / "loss_history.csv", index=False)

    if args.eval_input_raw:
        # Per-stream predictions under the same keys as OmniLearned's outputs__streams_*.npz, read downstream by the bootstrap subcommand.
        np.savez(out_dir / "predictions.npz", prediction=eval_pred, pid=eval_y)

    formula = _formula_str(best_variant, coef, intercept, args.degree)
    coef_str = "  ".join(f"λ{i+1}={c:.4f}" for i, c in enumerate(coef))
    summary_text = (
        f"variant: {best_variant}\n"
        f"degree:  {args.degree}\n"
        f"formula: {formula}\n"
        f"coefficients: {coef_str}  intercept={intercept:.4f}\n"
        f"train_mse: {train_mse:.6f}\n"
        f"val_mse:   {val_mse:.6f}\n"
        f"test_mse:  {test_mse:.6f}\n"
        f"avg_baseline_test_mse: {avg_test_mse:.6f}\n"
        f"improvement_vs_avg: {improvement:.1f}%\n"
    )
    (out_dir / "fit_summary.txt").write_text(summary_text)

    print(f"\nSaved {out_dir / 'loss_history.csv'}")
    print(f"Saved {out_dir / 'fit_summary.txt'}")


# ---------------------------------------------------------------------------
# average: the mean-prediction baseline
# ---------------------------------------------------------------------------

def average(args):
    """Computes the mean-prediction baseline: the train split's mean target, predicted for every stream.

    Returns nothing; writes run_<idx>/results/loss_history.csv for each --indices, or with --eval_dataset_size run_<idx>/shared_test<N>/loss_history.csv and predictions.npz, all in raw target units.

    `args`: the average subcommand's namespace.
    """
    # The targets of this size's splits, mapped back from z-scores to raw units.
    data_dir = get_processed_dir(REPO_ROOT, args.target_columns, args.dataset_size, args.task)
    if not split_file(data_dir, 'train').exists():
        print(f"Error: no data in {data_dir}. Please run scripts/preprocess_data.sh streams first.")
        return
    target_mean, target_std = target_stats(data_dir)
    y_train, y_val, y_test = (load_targets(split_file(data_dir, split)) * target_std + target_mean
                              for split in ('train', 'val', 'test'))

    mean_train = np.mean(y_train)

    train_loss = np.mean((y_train - mean_train) ** 2)
    val_loss = np.mean((y_val - mean_train) ** 2)

    if args.eval_dataset_size is None:
        test_loss = np.mean((y_test - mean_train) ** 2)
    else:
        y_shared_test = load_targets(shared_test_file(data_dir, args.eval_dataset_size)) * target_std + target_mean
        test_loss = np.mean((y_shared_test - mean_train) ** 2)
        # Per-stream predictions under the same keys as OmniLearned's outputs__streams_*.npz, read downstream by the bootstrap subcommand.
        # The prediction is the train mean, repeated for every stream.
        shared_pred = np.full_like(y_shared_test, mean_train, dtype=np.float64)

    # The results go in an "average" model folder, with the same numbers for every index, since the baseline has no randomness.
    for idx in args.indices:
        if args.eval_dataset_size is None:
            out_dir = get_results_dir(REPO_ROOT, args.target_columns, args.dataset_size, "average", idx, task=args.task)
        else:
            out_dir = get_shared_test_dir(REPO_ROOT, args.target_columns, args.dataset_size, "average", idx,
                                          eval_dataset_size=args.eval_dataset_size, task=args.task)
        out_path = out_dir / "loss_history.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame({
            "Epoch": [1],
            "Train_Loss": [train_loss],
            "Val_Loss": [val_loss],
            "Test_Loss": [test_loss]
        })
        df.to_csv(out_path, index=False)

        if args.eval_dataset_size is not None:
            np.savez(out_path.parent / "predictions.npz", prediction=shared_pred, pid=y_shared_test)

    print("Successfully generated global Average Dummy results!")
    print(f"Dummy Test MSE: {test_loss:.6f}")


# ---------------------------------------------------------------------------
# count-params: parameter counts of the trained stream checkpoints
# ---------------------------------------------------------------------------

COUNT_PARAMS_DOC = """Prints the parameter count of every model family from the trained stream checkpoints, as backbone / head / total.

Terminal only; writes nothing.

    python src/evaluate.py count-params
    python src/evaluate.py count-params --inspect PATH [PATH]

Every family is counted on all of its run_0 checkpoints across every size in COUNT_DATASET_SIZES, with a warning if they do not all agree.
Backbone is DeepSets' ``encoder`` / OmniLearned's ``body``; head is DeepSets' ``regressor`` / OmniLearned's ``classifier_head``.
OmniLearned's ``ema_body`` (a running average of ``body``, not extra model weights) and optimizer state are left out.

--inspect prints every component of one or two checkpoint files instead.
"""

COUNT_TARGET_COLUMNS = "3d_x_y_z"
COUNT_DATASET_SIZES = (40, 100, 300, 1000)
# OmniLearned model sizes to report.
# Only small has final runs so far.
OMNILEARNED_SIZES = ("small",)


def load_checkpoint(path):
    """Loads a checkpoint file onto the CPU.

    Returns what torch.load gives: a state_dict for DeepSets, a dict of components (body, classifier_head, ...) for OmniLearned.

    `path`: the checkpoint file.
    """
    import torch  # here, not at the top, so that results.py and plotting.py do not load torch
    return torch.load(path, map_location="cpu", weights_only=False)


def n_params(state):
    """Counts the parameters of a state_dict.

    Returns the total number of elements of its tensors; non-tensor entries are skipped.

    `state`: a {name: tensor} dict.
    """
    import torch
    return sum(v.numel() for v in state.values() if isinstance(v, torch.Tensor))


def deepsets_counts(path):
    """Counts the parameters of a DeepSets checkpoint.

    Returns (family label, (backbone, head)): the label names the hidden width (read from encoder.0.weight), the backbone is ``encoder`` and the head is everything else (``regressor``).

    `path`: a DeepSets best_model_epoch_*.pt state_dict.
    """
    sd = load_checkpoint(path)
    hidden = sd["encoder.0.weight"].shape[0]
    backbone = n_params({k: v for k, v in sd.items() if k.startswith("encoder.")})
    return f"DeepSets (hidden {hidden})", (backbone, n_params(sd) - backbone)


def omnilearned_counts(path):
    """Counts the parameters of an OmniLearned checkpoint.

    Returns (family label, (backbone, head)), backbone ``body`` and head ``classifier_head``; None if its model size, read from the run's hparams.json, is not in OMNILEARNED_SIZES.

    `path`: a best_model_.pt, with its run's hparams.json next to it.
    """
    hparams = json.loads((path.parent / "hparams.json").read_text())
    size = hparams["omnilearned_params"]["model_size"]["value"]
    if size not in OMNILEARNED_SIZES:
        return None
    ck = load_checkpoint(path)
    return f"OmniLearned-{size[0]}", (n_params(ck["body"]), n_params(ck["classifier_head"]))


def discover_checkpoints():
    """Finds the run_0 checkpoint of every trained stream model (deepsets* and omni* folders) at each of COUNT_DATASET_SIZES.

    Yields (path, counter), with counter the function that counts that checkpoint (deepsets_counts or omnilearned_counts).
    """
    for size in COUNT_DATASET_SIZES:
        dataset_dir = get_dataset_dir(REPO_ROOT, COUNT_TARGET_COLUMNS, size)
        for path in sorted(dataset_dir.glob("deepsets*/run_0/checkpoints/best_model_epoch_*.pt")):
            yield path, deepsets_counts
        for path in sorted(dataset_dir.glob("omni*/run_0/best_model_.pt")):
            yield path, omnilearned_counts


def summarize_params():
    """Prints the backbone / head / total table, one row per family (DeepSets first, then by total) and per distinct count.

    Returns nothing; also prints a warning for every family whose checkpoints disagree, and the checkpoints it could not read.
    """
    families = defaultdict(lambda: defaultdict(list))  # label -> (backbone, head) -> paths
    unreadable = []
    for path, counter in discover_checkpoints():
        try:
            result = counter(path)
        except Exception as e:  # e.g. a checkpoint a running job is rewriting
            unreadable.append((path, e))
            continue
        if result is not None:
            label, counts = result
            families[label][counts].append(path)

    order = sorted(families, key=lambda label: (not label.startswith("DeepSets"),
                                                min(sum(c) for c in families[label])))
    print(f"{'Model':<24} {'Backbone':>12} {'Head':>12} {'Total':>12}")
    print("-" * 63)
    for label in order:
        for backbone, head in sorted(families[label], key=lambda c: -len(families[label][c])):
            print(f"{label:<24} {backbone:>12,} {head:>12,} {backbone + head:>12,}")

    # Every checkpoint of a family should give the same counts; say so only if not.
    for label in order:
        by_counts = families[label]
        if len(by_counts) > 1:
            n_ckpts = sum(len(p) for p in by_counts.values())
            print(f"\nWARNING: {label} checkpoints disagree ({len(by_counts)} different counts "
                  f"across {n_ckpts} checkpoints). Minority ones:")
            for paths in sorted(by_counts.values(), key=len)[:-1]:
                for p in paths:
                    print(f"  {p.relative_to(REPO_ROOT)}")

    for path, e in unreadable:
        print(f"\nSkipped unreadable {path.relative_to(REPO_ROOT)}: {type(e).__name__}: {e}")


def inspect_checkpoint(path):
    """Prints every top-level entry of one checkpoint: the parameter count of a tensor or of a dict of tensors, the length of any other dict, and the value of anything else.

    Returns nothing.

    `path`: the checkpoint file.
    """
    import torch
    obj = load_checkpoint(path)
    print(f"=== {path} ===")
    if not isinstance(obj, dict):
        print(f"  (not a dict: {type(obj).__name__})")
        return
    for key, val in obj.items():
        if isinstance(val, torch.Tensor):
            print(f"  {key + ':':30s} {val.numel():>15,} params")
        elif isinstance(val, dict) and val and all(isinstance(v, torch.Tensor) for v in val.values()):
            print(f"  {key + ':':30s} {n_params(val):>15,} params")
        elif isinstance(val, dict):
            print(f"  {key + ':':30s} (dict with {len(val)} entries)")
        else:
            print(f"  {key + ':':30s} {val}")
    print()


def count_params(args):
    """Prints the parameter table, or with --inspect the components of one or two checkpoints (see COUNT_PARAMS_DOC).

    Returns nothing.

    `args`: the count-params subcommand's namespace.
    """
    if args.inspect:
        if len(args.inspect) > 2:
            args.parser.error("--inspect takes at most 2 paths")
        for path in args.inspect:
            inspect_checkpoint(path)
        return
    summarize_params()


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# cosmo-r2: test R^2 of a CosmoBench run (Figure 2 of the paper)
# ---------------------------------------------------------------------------

COSMO_TARGETS = ("Omega_m", "sigma_8")
COSMO_R2_CSV = "cosmo_r2.csv"


def bootstrap_r2(predictions, targets, n_boot, seed):
    """Resamples the test samples with replacement n_boot times, as OmniCosmos does, and computes R^2 of each target on each resample.

    Returns an (n_boot, n_targets) array.

    `predictions`, `targets`: (n_test, n_targets) arrays, in the same units.
    `n_boot`: the number of resamples.
    `seed`: the RNG seed.
    """
    from sklearn.metrics import r2_score
    rng = np.random.default_rng(seed)
    n_test = len(targets)
    out = np.empty((n_boot, targets.shape[1]))
    for b in range(n_boot):
        idx = rng.integers(0, n_test, size=n_test)
        out[b] = r2_score(targets[idx], predictions[idx], multioutput="raw_values")
    return out


def cosmo_r2(args):
    """Scores one CosmoBench run (scripts/train_omnilearned.sh with TARGET=camels or quijote) on the full CosmoBench test split.

    Reads the run's outputs__<target>_<rank>.npz files (one per GPU of `omnilearned evaluate`, each a contiguous part
    of the test split), and writes <run_dir>/results/cosmo_r2.csv: one row per target (Omega_m, sigma_8) with the test
    R^2, the std of R^2 over n_boot bootstrap resamples of the test set, and the number of test simulations.
    The targets are not standardized in the CosmoBench data, so R^2 is in their own units.
    """
    from sklearn.metrics import r2_score
    run_dir = Path(args.run_dir).resolve()
    dataset = run_dir.parent.parent.name.split("_")[0]
    files = sorted(run_dir.glob(f"outputs__{dataset}_*.npz"), key=lambda f: int(f.stem.rsplit("_", 1)[1]))
    if not files:
        raise FileNotFoundError(f"No outputs__{dataset}_*.npz in {run_dir}; run omnilearned evaluate first")
    parts = [np.load(f) for f in files]
    predictions = np.concatenate([d["prediction"].reshape(len(d["prediction"]), -1) for d in parts])
    targets = np.concatenate([d["pid"].reshape(len(d["pid"]), -1) for d in parts])
    r2 = r2_score(targets, predictions, multioutput="raw_values")
    boot = bootstrap_r2(predictions, targets, args.n_boot, args.seed)
    table = pd.DataFrame({"Target": COSMO_TARGETS[:targets.shape[1]], "R2": r2,
                          "R2_Bootstrap_Std": boot.std(axis=0), "N_Test": len(targets)})
    out = run_dir / "results" / COSMO_R2_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"Saved {out}")


def parse_args():
    """Reads the subcommand and its options from the command line.

    Returns the argparse namespace; its `func` is the subcommand's function.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    raw = argparse.RawDescriptionHelpFormatter

    p = sub.add_parser("summary", help="loss_history.csv and plots of an OmniLearned run",
                       description="Export Train/Val/Test MSE to CSV and Plot Curves")
    p.add_argument('--json_path', type=str, default="../training_.json")
    p.add_argument('--npz_glob', type=str, default="../outputs__streams_*.npz",
                   help="Glob pattern matching one npz file per DDP rank. "
                        "Single-GPU runs have exactly one match (rank 0); "
                        "DDP runs (1x4, multinode) have one per rank, and all "
                        "matches are concatenated so Test MSE reflects the full "
                        "test set, not just rank 0's shard.")
    p.add_argument('--output_csv', type=str, default="./loss_history.csv")
    p.add_argument('--target_stats', type=str, default=None,
                   help="target_stats.npz of a downstream run's data. "
                        "Omit for proxy pretrains.")
    p.add_argument('--ref', action='append', default=[],
                   help="Reference horizontal line on the R^2 plot. "
                        "Format 'LABEL:VAL1,VAL2,...' (one value per target). "
                        "Repeatable; caller (shell script) is responsible for what "
                        "the label means (e.g. paper scratch, paper finetune).")
    p.set_defaults(func=summary)

    p = sub.add_parser("bootstrap", help="bootstrap error bar of a run's shared-test MSE",
                       description=bootstrap.__doc__, formatter_class=raw)
    p.add_argument('--repo_root', type=str, default="..")
    p.add_argument('--target_columns', type=str, default="3d_x_y_z")
    p.add_argument('--task', type=str, choices=list(TASKS), default=DEFAULT_TASK)
    p.add_argument('--dataset_size', type=int)
    p.add_argument('--target_model', type=str)
    p.add_argument('--run_dir', type=str, default=None,
                   help="One runs/<task>_<target_columns>_<size>/<model>/run_<idx> dir instead of "
                        "--dataset_size/--target_model/--run_idxs; its target stats are read "
                        "from its dataset's data/processed/streams/<dataset>/streams/.")
    p.add_argument('--run_idxs', nargs='+', type=int, default=[0],
                   help="Which run(s) to bootstrap (default: just run_0 -- bootstrap "
                        "fixes a single trained model, it's not a cross-seed statistic).")
    p.add_argument('--eval_dataset_size', type=int, default=EVAL_DATASET_SIZE)
    p.add_argument('--n_boot', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    p.set_defaults(func=bootstrap)

    p = sub.add_parser("cosmo-r2", help="test R^2 of a CosmoBench run, with bootstrap stds",
                       description=cosmo_r2.__doc__, formatter_class=raw)
    p.add_argument('--run_dir', type=str, required=True, help="A runs/<camels|quijote>_<N>/<model>/run_<idx> dir")
    p.add_argument('--n_boot', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    p.set_defaults(func=cosmo_r2)

    p = sub.add_parser("eigen-baseline", help="PCA-eigenvalue regression baseline",
                       description=EIGEN_BASELINE_DOC, formatter_class=raw)
    p.add_argument("--input_raw", required=True,
                   help="Path to raw HDF5 dataset (prog_mass_reg_dataset_*.h5)")
    p.add_argument("--output_dir", required=True,
                   help="Directory for results (loss_history.csv and fit_summary.txt)")
    p.add_argument("--variant", choices=["linear", "power_law", "auto"], default="power_law",
                   help="Feature variant: linear (√λ), power_law (log10(√λ), default), "
                        "auto=pick best val MSE")
    p.add_argument("--degree", type=int, default=1,
                   help="Polynomial degree for features (default: 1)")
    p.add_argument("--eval_input_raw", default=None,
                   help="If set, score the already-selected (best-val) variant against "
                        "this file's test split instead of --input_raw's own. Requires "
                        "--eval_dataset_size. Writes to "
                        "shared_test<eval_dataset_size>/loss_history.csv.")
    p.add_argument("--eval_dataset_size", type=int, default=None,
                   help="Dataset size label for --eval_input_raw's output subdir naming.")
    p.set_defaults(func=eigen_baseline)

    p = sub.add_parser("average", help="mean-prediction baseline",
                       description="Generate a simple global-average baseline result.")
    p.add_argument("--target_columns", type=str, default="3d_x_y_z",
                   help="Feature set key, e.g. 3d_x_y_z")
    p.add_argument("--task", type=str, choices=list(TASKS), default=DEFAULT_TASK,
                   help="Regression task (sets the experiment-folder prefix).")
    p.add_argument("--dataset_size", type=int, choices=VALID_DATASET_SIZES, required=True,
                   help="Dataset size used in first-level folder naming.")
    p.add_argument("--indices", nargs="+", type=int, default=[0],
                   help="Run indices to emit, e.g. --indices 0 1 2")
    p.add_argument("--eval_dataset_size", type=int, choices=VALID_DATASET_SIZES, default=None,
                   help="If set, score mean_train against this dataset_size's test split "
                        "(the shared_test<N>/ copy in --dataset_size's data folder) "
                        "instead of --dataset_size's own (train split unaffected). Writes "
                        "run_<idx>/shared_test<N>/loss_history.csv (+ predictions.npz) instead "
                        "of run_<idx>/results/loss_history.csv.")
    p.set_defaults(func=average)

    p = sub.add_parser("count-params", help="parameter counts of the trained checkpoints",
                       description=COUNT_PARAMS_DOC, formatter_class=raw)
    p.add_argument("--inspect", nargs="+", metavar="PATH", type=Path,
                   help="print every component of 1 or 2 checkpoint files")
    p.set_defaults(func=count_params, parser=p)

    return parser.parse_args()


def main():
    """Runs the subcommand given on the command line."""
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
