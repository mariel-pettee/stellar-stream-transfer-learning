"""Collects the shared-test results of the runs into the paper's outputs: the CSV, Figure 1, the appendix R^2 table and the residual figures.

build_table is the entry point of reproduce_paper_results/reproduce_main_figure.ipynb. The figures are drawn by plotting.py.
The command line has three subcommands:

    python src/results.py print SIZE:MODEL[:RUNS] ...   # the R^2 of runs in the terminal, or --table for the appendix table
    python src/results.py fig1                          # Figure 1 of the reproduction, from the runs in runs/
    python src/results.py fig2                          # Figure 2 of the reproduction (CosmoBench), from the runs in runs/
"""
import argparse
import itertools
import os
import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import plotting
from evaluate import load_predictions
from utils import (
    BOOTSTRAP_CSV,
    DEFAULT_TASK,
    EVAL_DATASET_SIZE,
    REPO_ROOT,
    SHARED_TEST_CSV,
    TASKS,
    dataset_key,
    get_loss_history_csv_path,
    get_model_dir,
    get_run_dir,
    get_shared_test_dir,
    get_target_stats_path,
    shared_test_dirname,
    split_bounds,
    validate_dataset_size,
)


# ---------------------------------------------------------------------------
# Model registry: names, categories, ranks and colors of the models, and the model lists of the paper's figure and table
# ---------------------------------------------------------------------------

# Three names per model: (folder name, display name, plain-text name).
# The folder name is the model folder under runs/<dataset_key>/.
# The display name is the Model_Name of the CSV, and the code that orders, colors and groups models keys on it.
# The plain-text name is the label in `results.py print`; with λ written in LaTeX it is also the label in the figure legend and the LaTeX table (see PRETTY_MODEL_NAMES).
# The lr-swept baselines are in LR_SWEEPS instead.
_EIGENVALUE_REGRESSION = [
    ("eigenvalue_regression", "eigenvalue_regression", "Eigenvalue Regression"),
]
_PHYSICS_MODELS = [
    ("omnilearned_jet_finetune", "OmniLearned_Finetune", "OmniLearned (HEP Jets)"),
    ("omnicosmos_camels_finetune", "OmniCosmos_CAMELS", "OmniCosmos-C"),
    ("omnicosmos_quijote_finetune", "OmniCosmos_Quijote", "OmniCosmos-Q"),
]
# In rank order (see _RANK_TABLES): by rough information content.
_GEOMETRIC_PROXIES = [
    ("omnilearned_proxy_cube_finetune", "proxy_cube", "Cube"),
    ("omnilearned_proxy_bounded_ball_finetune", "proxy_bounded_ball", "Bounded Ball"),
    ("omnilearned_proxy_gaussian_ball_finetune", "proxy_gaussian_ball", "Gaussian Ball"),
    ("omnilearned_proxy_box_finetune", "proxy_box", "Box"),
    ("omnilearned_proxy_bounded_ellipsoid_finetune", "proxy_bounded_ellipsoid", "Bounded Ellipsoid"),
    ("omnilearned_proxy_gaussian_ellipsoid_finetune", "proxy_gaussian_ellipsoid", "Gaussian Ellipsoid"),
]
# In rank order. Only lambda1 is in the paper; lambda2 and lambda3 are optional.
_PCA_PROXIES = [
    ("omnilearned_proxy_eigen_lambda1_finetune", "proxy_stream_eigenvalues_lambda1", "Real-Stream PCA (λ1)"),
    ("omnilearned_proxy_eigen_lambda2_finetune", "proxy_stream_eigenvalues_lambda2", "Real-Stream PCA (λ2)"),
    ("omnilearned_proxy_eigen_lambda3_finetune", "proxy_stream_eigenvalues_lambda3", "Real-Stream PCA (λ3)"),
]
_SINGLE_LR_MODELS = _EIGENVALUE_REGRESSION + _PHYSICS_MODELS + _GEOMETRIC_PROXIES + _PCA_PROXIES

# The two baselines trained at several learning rates.
# Folder names: the default lr has no suffix (deepsets), every other lr is <base>_lr<lr> (deepsets_lr5e-4).
# default_lr must match the LR default of the runner named next to it.
# Each size gets one point in the figure, named <base>_ValLR (see select_sweep_lr), and every lr gets a row in the table.
# name labels that point in the legend, without its lr, which the paper explains.
# table_name labels it in the table, where the per-lr rows (named by label) sit next to it and a plain name would read as the default lr.
LR_SWEEPS = {
    'OmniLearned_Scratch': {'default_lr': '5e-5',  # scripts/train_omnilearned.sh
                            'lrs': ('1e-5', '5e-5', '1e-4', '5e-4', '1e-3'),
                            'name': "OmniLearned (Scratch)",
                            'table_name': "OmniLearned (Scratch, val-selected lr)",
                            'label': "OmniLearned (Scratch, {})"},
    'DeepSets':            {'default_lr': '1e-3',  # scripts/train_deepsets.sh
                            'lrs': ('1e-4', '5e-4', '1e-3', '5e-3', '1e-2'),
                            'name': "DeepSets",
                            'table_name': "DeepSets (val-selected lr)",
                            'label': "DeepSets ({})"},
}
VAL_SELECTED_SUFFIX = '_ValLR'
SCRATCH_MODEL = 'OmniLearned_Scratch'
VAL_SELECTED_SCRATCH_MODEL = SCRATCH_MODEL + VAL_SELECTED_SUFFIX
# The scratch runner's default epochs, spelled out in its `print --compact` name (as each lr sweep's default lr is) so it compares with the _ep<N> variants.
SCRATCH_DEFAULT_EPOCHS = "100"

# Models with one run only (folder names): a deterministic fit and the mean baseline.
SINGLE_RUN_MODELS = {"eigenvalue_regression", "average"}

# Names shown in the figure legend and the LaTeX table, by display name.
# Unlisted names are shown with underscores replaced by spaces; the lr-swept models (LR_SWEEPS) are named in pretty_model_name.
PRETTY_MODEL_NAMES = {
    **{display: re.sub(r"λ(\d)", r"$\\lambda_\1$", plain) for _, display, plain in _SINGLE_LR_MODELS},
    # The names of three proxies in paper_runs.tar.gz and the paper's CSV.
    'proxy_box_a':           'Box',
    'proxy_bounded_ellipsoid_a': 'Bounded Ellipsoid',
    'proxy_gaussian_ellipsoid_sigmax': 'Gaussian Ellipsoid',
    # Optional models, not in the paper's default list.
    'OmniLearned_Scratch_M': 'OmniLearned-m (Scratch)',
    'OmniLearned_Finetune_M': 'OmniLearned-m (HEP Jets)',
}

# Names in `print --compact`, by folder name without its _lr<LR> / _ep<N> suffix. A folder not listed prints as is.
FOLDER_NAMES = {
    "average": "Mean Baseline",
    **{base.lower(): sweep["name"] for base, sweep in LR_SWEEPS.items()},
    **{folder: plain for folder, _, plain in _SINGLE_LR_MODELS},
}

# Four model categories, each with its own marker and colors in CATEGORY_STYLE.
# baseline: no pretraining.
# physics: pretrained on another physics domain (HEP jets, cosmological simulations).
# synthetic: pretrained on a geometric proxy.
# eigen: the PCA eigenvalue proxy, real streams with a new target, so neither a baseline nor a geometric proxy.
# Colors are hand-picked rather than a colormap, because the advisor found that a gradient reads as shades of one thing.
CATEGORY_ORDER = ['baseline', 'physics', 'synthetic', 'eigen']
CATEGORY_STYLE = {
    'baseline':  {'marker': 'o', 'colors': ['#999999', '#a6763d', '#5b7c8d', '#1a1a1a']},
    'physics':   {'marker': 's', 'colors': ['#e6550d', '#d62728', '#d4a017']},
    'synthetic': {'marker': '^', 'colors': ['#1f77b4', '#17becf', '#2ca02c',
                                            '#9467bd', '#08306b', '#66c2a5']},
    'eigen':     {'marker': 'D', 'colors': ['#c51b8a']},
}

# Optional models (not in the paper's list) get a fixed shade of their base model's color instead of a category swatch.
# So adding one never recolors the paper's models, and a figure without them is unchanged.
OPTIONAL_MODEL_COLORS = {
    'omnilearned_scratch_m':            '#2c4a5a',  # OmniLearned Scratch '#5b7c8d'
    # lr sweeps: the per-lr rows appear only in the table, so these colors are never drawn; they only keep those rows out of the category swatches.
    # The val-selected point takes the default-lr model's place in the figure, and its swatch.
    'omnilearned_scratch_lr':           '#5b7c8d',
    'deepsets_lr':                      '#a6763d',
    'omnilearned_finetune_m':           '#a63603',  # OmniLearned Finetune '#e6550d'
    'proxy_stream_eigenvalues_lambda2': '#f768a1',  # Real-Stream PCA '#c51b8a'
    'proxy_stream_eigenvalues_lambda3': '#7a0177',
}

# The order of the models in the legend and in the table, within each category.
# Keys are lowercase substrings of display or folder names (see _rank).
_RANK_TABLES = {
    'baseline': {
        'eigenvalue_regression': 1,
        'deepsets_vallr': 1.9,         # first DeepSets row of the table; the figure's only DeepSets point
        'deepsets_lr1e-4': 1.93,       # table only, in lr order around the default 1e-3
        'deepsets_lr5e-4': 1.96,
        'deepsets': 2,                 # the default lr, 1e-3
        'deepsets_lr5e-3': 2.05,
        'deepsets_lr1e-2': 2.1,
        'omnilearned_scratch_vallr': 2.9,   # first scratch row of the table; the figure's only scratch point
        'omnilearned_scratch_lr1e-5': 2.95, # table only, in lr order around the default 5e-5
        'omnilearned_scratch': 3,
        'omnilearned_scratch_lr1e-4': 3.1,
        'omnilearned_scratch_lr5e-4': 3.2,
        'omnilearned_scratch_lr1e-3': 3.3,
        'omnilearned_scratch_m': 3.5,  # optional, next to OmniLearned Scratch
    },
    # Most distant domain first.
    'physics': {
        'omnilearned_finetune': 0,      # HEP jets, the most distant domain
        'omnilearned_jet_finetune': 0,  # the same model by its folder name
        'omnilearned_finetune_m': 0.5,  # optional, next to OmniLearned Finetune
        'omnicosmos_camels':    1,      # cosmological, smaller-scale (CAMELS)
        'omnicosmos_quijote':   2,      # cosmological, larger-scale (Quijote)
    },
    'synthetic': {display: i for i, (_, display, _) in enumerate(_GEOMETRIC_PROXIES)},
    'eigen': {display: i for i, (_, display, _) in enumerate(_PCA_PROXIES)},
}

# The runs (seeds) of the paper's figure and table at each size; must match `indices` in reproduce_paper_results/reproduce_main_figure.ipynb.
FIGURE_RUNS = {40: range(10), 100: range(10), 300: range(3), 1000: range(3)}
PAPER_SIZES = tuple(FIGURE_RUNS)


def _sweep_rows(base):
    """Gives the `print --table` rows of one lr sweep.

    Returns [(folder, name), ...]: first the val-selected row (no folder of its own; per size, the lr with the lowest mean best-val loss), then one row per lr; folders are the swept model's name in lowercase, which sweep_base matches too.

    `base`: an LR_SWEEPS key, e.g. 'DeepSets'.
    """
    sweep, folder = LR_SWEEPS[base], base.lower()
    return ([(folder + VAL_SELECTED_SUFFIX.lower(), sweep["table_name"])]
            + [(folder if lr == sweep["default_lr"] else f"{folder}_lr{lr}", sweep["label"].format(f"lr {lr}"))
               for lr in sweep["lrs"]])


# `print --table`: the rows of the appendix table, as (folder, name) in table order. The table has one PCA row, named without its λ.
TABLE_MODELS = (
    [(folder, plain) for folder, _, plain in _EIGENVALUE_REGRESSION]
    + _sweep_rows("DeepSets")
    + _sweep_rows("OmniLearned_Scratch")
    + [(folder, plain) for folder, _, plain in _PHYSICS_MODELS + _GEOMETRIC_PROXIES]
    + [(_PCA_PROXIES[0][0], "Real-Stream PCA")]
)
_VAL_SELECTED_FOLDERS = {base.lower() + VAL_SELECTED_SUFFIX.lower() for base in LR_SWEEPS}

def _sweep_models(base):
    """Gives every lr of one sweep as (folder, display name): ('deepsets', 'DeepSets'), ('deepsets_lr1e-4', 'DeepSets_lr1e-4'), ..."""
    sweep = LR_SWEEPS[base]
    return [(base.lower(), base) if lr == sweep["default_lr"] else (f"{base.lower()}_lr{lr}", f"{base}_lr{lr}")
            for lr in sweep["lrs"]]


# `fig1`: the models of Figure 1 of the reproduction, as (folder, display name).
# DeepSets and OmniLearned from scratch run at every lr of their sweep; the figure shows the val-selected lr (select_sweep_lr).
# Only the PCA proxy of the paper (lambda1) is listed.
FIG1_MODELS = (
    [(folder, display) for folder, display, _ in _EIGENVALUE_REGRESSION]
    + _sweep_models("DeepSets") + _sweep_models("OmniLearned_Scratch")
    + [(folder, display) for folder, display, _ in _PHYSICS_MODELS + _GEOMETRIC_PROXIES + _PCA_PROXIES[:1]]
)
# The paper's seeds: 10 at N = 24 and 60, 3 at N = 180 and 600.
FIG1_SEEDS = FIGURE_RUNS


# ---------------------------------------------------------------------------
# Names, categories and styles
# ---------------------------------------------------------------------------

def pretty_model_name(name, table=False):
    """Gives the legend or table name of a model.

    Returns the lr-swept models' LR_SWEEPS name, table_name or label, and the PRETTY_MODEL_NAMES entry of the others.

    `name`: a display name (Model_Name).
    `table`: name the val-selected row for the table.
    """
    val_base = name[:-len(VAL_SELECTED_SUFFIX)] if name.endswith(VAL_SELECTED_SUFFIX) else None
    if val_base in LR_SWEEPS:
        return LR_SWEEPS[val_base]['table_name' if table else 'name']
    base = sweep_base(name)
    if base is not None:
        return LR_SWEEPS[base]['label'].format(rf"lr $= {_latex_lr(sweep_lr(name))}$")
    return PRETTY_MODEL_NAMES.get(name, name.replace('_', ' '))


def sweep_base(name):
    """Finds which swept model (an LR_SWEEPS key) a name belongs to.

    Returns the LR_SWEEPS key, or None if the name is not in a sweep:
    - 'DeepSets' -> 'DeepSets'; 'DeepSets_lr5e-4' -> 'DeepSets'
    - 'deepsets_lr5e-4' -> 'DeepSets' (case-insensitive, for folder names)
    - 'omnilearned_scratch_lr1e-4_ep50' -> None (extra text after the lr)
    - 'OmniCosmos_CAMELS' -> None (not swept)

    `name`: a display name (Model_Name) or a folder name.
    """
    for base in LR_SWEEPS:
        if re.fullmatch(rf"{base}(_lr\d+(\.\d+)?e-?\d+)?", name, flags=re.IGNORECASE):
            return base
    return None


def _is_default_lr(name, base):
    """('deepsets', 'DeepSets') -> True; ('DeepSets_lr5e-4', 'DeepSets') -> False."""
    return name.lower() == base.lower()


def sweep_lr(name):
    """Gives the learning rate of a swept model's name.

    Returns the lr as a string: 'OmniLearned_Scratch' -> '5e-5' (its default_lr); 'DeepSets_lr5e-4' -> '5e-4'.

    `name`: a name that sweep_base recognizes.
    """
    base = sweep_base(name)
    return LR_SWEEPS[base]['default_lr'] if _is_default_lr(name, base) else name[len(base + '_lr'):]


def _latex_lr(lr):
    """'2e-4' -> '2\\times10^{-4}' (math mode, without the dollar signs)."""
    mantissa, exponent = lr.split('e')
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def pretty_dataset_label(ds_key):
    """Gives the label of a dataset size: the size of its train split.

    Returns e.g. '6,000' for 'prog_mass_3d_x_y_z_10000'; the key itself if it does not end in a size.

    `ds_key`: a dataset_key; its size counts train+val+test.
    """
    m = re.search(r'(\d+)$', ds_key)
    if not m:
        return ds_key
    return f"{split_bounds(int(m.group(1)))[0]:,}"


def _rank(name, rank_table):
    """Rank of the longest rank_table key contained in the name (case-insensitive); 99 if none."""
    n = name.lower()
    for key in sorted(rank_table, key=len, reverse=True):
        if key in n:
            return rank_table[key]
    return 99


def categorize_model(name):
    """Assigns a model to one of the four categories (see CATEGORY_ORDER).

    Returns 'baseline', 'physics', 'synthetic' or 'eigen'.

    `name`: a display name or folder name, matched case-insensitively by substring.
    """
    n = name.lower()
    if 'stream_eigenvalues' in n or 'eigen_lambda1' in n:
        return 'eigen'
    if 'omnilearned_finetune' in n or 'jet_finetune' in n or 'omnicosmos' in n:
        return 'physics'
    if 'scratch' in n or 'deepsets' in n or n == 'eigenvalue_regression':
        return 'baseline'
    return 'synthetic'


def build_model_styles(models):
    """Gives every model its marker (one per category) and color (one per model) for the figure.

    Returns [(model, marker, color), ...], grouped by category in CATEGORY_ORDER and ranked within each; raises ValueError if a category has more models than colors.

    `models`: the Model_Names to draw.
    """
    by_category = defaultdict(list)
    for m in models:
        by_category[categorize_model(m)].append(m)

    out = []
    for cat in CATEGORY_ORDER:
        members = by_category.get(cat, [])
        if not members:
            continue
        members = sorted(members, key=lambda m: _rank(m, _RANK_TABLES[cat]))
        style = CATEGORY_STYLE[cat]
        colors = style['colors']
        # Category swatches go to the non-optional members only, in rank order.
        regular = [m for m in members if _optional_color(m) is None]
        if len(regular) > len(colors):
            raise ValueError(
                f"Category '{cat}' has {len(regular)} members but "
                f"only {len(colors)} colors defined in CATEGORY_STYLE — add more."
            )
        color_of = dict(zip(regular, colors))
        for member in members:
            color = color_of.get(member) or _optional_color(member)
            out.append((member, style['marker'], color))
    return out


def _optional_color(name):
    """Fixed color from OPTIONAL_MODEL_COLORS (longest key contained in the name), or None for the paper's models."""
    n = name.lower()
    for key in sorted(OPTIONAL_MODEL_COLORS, key=len, reverse=True):
        if key in n:
            return OPTIONAL_MODEL_COLORS[key]
    return None


# ---------------------------------------------------------------------------
# Aggregation over runs and lr selection
# ---------------------------------------------------------------------------

def load_one_run(csv_path, epochs, error_column=None):
    """Reads one run's CSV and picks its best-val epoch.

    Returns (best_val, test_at_best, error_at_best), with error_at_best None if error_column is None; None if the CSV is missing, unreadable or has no epoch within the cutoff.

    `csv_path`: the run's CSV (shared_test10000/bootstrap.csv in the notebook).
    `epochs`: cutoff; rows with Epoch above it are ignored.
    `error_column`: the uncertainty column to read too (Test_Loss_Bootstrap_Std in the notebook), or None.
    """
    if not os.path.exists(csv_path):
        return None

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Error reading {csv_path}: {e}")
        return None

    # Keep epochs <= epochs (the first `epochs` rows if there is no Epoch column).
    if "Epoch" in df.columns:
        df_sub = df[df["Epoch"] <= epochs].copy()
    else:
        df_sub = df.head(epochs).copy()

    if df_sub.empty:
        return None

    # Required columns.
    if "Val_Loss" not in df_sub.columns or "Test_Loss" not in df_sub.columns:
        raise ValueError(f"Missing Val_Loss/Test_Loss in {csv_path}. Columns: {list(df_sub.columns)}")
    if error_column is not None and error_column not in df_sub.columns:
        raise ValueError(f"Missing {error_column} in {csv_path}. Columns: {list(df_sub.columns)}")

    best_idx = df_sub["Val_Loss"].idxmin()
    best_val = float(df_sub.loc[best_idx, "Val_Loss"])
    test_at_best = float(df_sub.loc[best_idx, "Test_Loss"])
    error_at_best = float(df_sub.loc[best_idx, error_column]) if error_column is not None else None
    return best_val, test_at_best, error_at_best


def summarize_model(repo_root, target_columns, dataset_size, target_model, indices, epochs, display_name=None, test_csv_name="results/loss_history.csv", error_column=None, combine_errors=False, task=DEFAULT_TASK):
    """Aggregates one model at one dataset size over the runs in `indices`.

    Returns (display_row, plot_row): formatted strings for the CSV, and numbers for the figure, the LaTeX table and select_sweep_lr; (None, None) if no run has a result.

    `repo_root`: the repo root, where the experiment folders are.
    `target_columns`, `dataset_size`: pick the experiment folder, e.g. 3d_x_y_z and 1000.
    `target_model`: the on-disk folder name, used to resolve paths.
    `indices`: the run indices (seeds) to aggregate.
    `epochs`: the epoch cutoff passed to load_one_run.
    `display_name`: the name in the CSV and plots; defaults to target_model.
    `test_csv_name`: the CSV inside each run dir (shared_test10000/bootstrap.csv in the notebook).
    `error_column`: the uncertainty column passed to load_one_run (Test_Loss_Bootstrap_Std in the notebook), or None.
    `combine_errors`: with error_column, add the standard error of the mean over seeds to it in quadrature.
    `task`: 'prog_mass' or 'subhalo', the experiment folder prefix.
    """
    val_list = []
    test_list = []
    error_list = []
    ds_key = dataset_key(target_columns, dataset_size, task)
    if display_name is None:
        display_name = target_model

    for idx in indices:
        path = get_run_dir(repo_root, target_columns, dataset_size, target_model, idx, task) / test_csv_name

        res = load_one_run(path, epochs, error_column=error_column)
        if res is None:
            continue
        val, test, error = res
        val_list.append(val)
        test_list.append(test)
        if error is not None:
            error_list.append(error)

    if len(val_list) == 0:
        return None, None

    model_name = f"{ds_key}+{display_name}"

    # CSV row; _sort orders the CSV by mean test MSE.
    display_row = {
        "Model": model_name,
        "_sort": float(np.mean(test_list)),
        "n_indices": len(val_list)
    }
    # Numeric row for the figure, the table and select_sweep_lr.
    plot_row = {
        "Model": model_name,
        "Dataset": ds_key,
        "Model_Name": display_name,
        "n_indices": len(val_list)
    }

    # stat = mean of the runs' error_column (bootstrap std).
    if error_column is not None and error_list:
        mean_val = float(np.mean(val_list))
        mean_test = float(np.mean(test_list))
        stat_error = float(np.mean(error_list))

        if combine_errors and len(test_list) > 1:
            # total = sqrt(seed s.e.m.^2 + stat^2): the seed term is the standard error of the mean over seeds (sample std / sqrt(n_runs)).
            # stat is not divided by sqrt(n_runs), since every seed is scored on the same test set and its sampling error does not average out.
            seed_std_val = float(np.std(val_list, ddof=1) / np.sqrt(len(val_list)))
            seed_std_test = float(np.std(test_list, ddof=1) / np.sqrt(len(test_list)))
            total_val = float(np.sqrt(seed_std_val ** 2 + stat_error ** 2))
            total_test = float(np.sqrt(seed_std_test ** 2 + stat_error ** 2))

            display_row["Best Val MSE"] = f"{mean_val:.4f} ± {total_val:.4f} (stat {stat_error:.4f})"
            display_row["Test MSE (at best val)"] = f"{mean_test:.4f} ± {total_test:.4f} (stat {stat_error:.4f})"

            plot_row["Mean Val MSE"] = mean_val
            plot_row["Std Val MSE"] = total_val
            plot_row["Stat Std Val MSE"] = stat_error
            plot_row["Mean Test MSE"] = mean_test
            plot_row["Std Test MSE"] = total_test
            plot_row["Stat Std Test MSE"] = stat_error
        else:
            # One run (or combine_errors off): the error bar is stat alone.
            display_row["Best Val MSE"] = f"{mean_val:.4f} ± {stat_error:.4f}"
            display_row["Test MSE (at best val)"] = f"{mean_test:.4f} ± {stat_error:.4f}"

            plot_row["Mean Val MSE"] = mean_val
            plot_row["Std Val MSE"] = stat_error
            plot_row["Mean Test MSE"] = mean_test
            plot_row["Std Test MSE"] = stat_error

    # No error column, one run: the value alone.
    elif len(val_list) == 1:
        display_row["Best Val MSE"] = val_list[0]
        display_row["Test MSE (at best val)"] = test_list[0]

        plot_row["Mean Val MSE"] = val_list[0]
        plot_row["Std Val MSE"] = 0.0
        plot_row["Mean Test MSE"] = test_list[0]
        plot_row["Std Test MSE"] = 0.0

    # No error column, two runs: [min, max], plotted as mean ± half the range.
    elif len(val_list) == 2:
        val_min, val_max = min(val_list), max(val_list)
        test_min, test_max = min(test_list), max(test_list)

        display_row["Best Val MSE"] = f"[{val_min:.4f}, {val_max:.4f}]"
        display_row["Test MSE (at best val)"] = f"[{test_min:.4f}, {test_max:.4f}]"

        plot_row["Mean Val MSE"] = np.mean(val_list)
        plot_row["Std Val MSE"] = (val_max - val_min) / 2
        plot_row["Mean Test MSE"] = np.mean(test_list)
        plot_row["Std Test MSE"] = (test_max - test_min) / 2

    # No error column, three or more runs: mean ± population std.
    else:
        mean_val, std_val = np.mean(val_list), np.std(val_list)
        mean_test, std_test = np.mean(test_list), np.std(test_list)

        display_row["Best Val MSE"] = f"{mean_val:.4f} ± {std_val:.4f}"
        display_row["Test MSE (at best val)"] = f"{mean_test:.4f} ± {std_test:.4f}"

        plot_row["Mean Val MSE"] = mean_val
        plot_row["Std Val MSE"] = std_val
        plot_row["Mean Test MSE"] = mean_test
        plot_row["Std Test MSE"] = std_test

    return display_row, plot_row


def requested_sweeps(model_list, task):
    """Collects, for each dataset size and swept model, the lrs that model_list asks for.

    Returns {(dataset key, swept model): set of display names}, e.g. {('prog_mass_3d_x_y_z_1000', 'DeepSets'): {'DeepSets', 'DeepSets_lr1e-4', ...}}; the default lr's name has no _lr suffix.

    It reads the list rather than the results, so that select_sweep_lr can tell an lr that has not run yet from one that was never asked for.

    `model_list`: build_table's list of (target_columns, dataset_size, folder name, display name).
    `task`: 'prog_mass' or 'subhalo', the prefix of the dataset key.
    """
    requested = defaultdict(set)
    for target_columns, dataset_size, target_model, display_name in model_list:
        name = display_name or target_model
        base = sweep_base(name)
        if base is not None:
            requested[(dataset_key(target_columns, dataset_size, task), base)].add(name)
    return requested


def select_sweep_lr(plot_rows, n_required, requested, partial_default=False):
    """Picks the point the figure shows for each lr-swept model (LR_SWEEPS) at each dataset size.

    The rule; a model asked for at one lr only is not a sweep and keeps its own row:
    - Every requested lr has all n_required seeds: the lr with the lowest mean best-val loss (ties go to the smaller lr).
    - The sweep is unfinished but the default lr has all its seeds: the default lr.
    - Neither: nothing for that model at that size.

    Returns (selected, val_rows, fallback_rows, status):
    - selected: {(Dataset, swept model): the chosen Model_Name}, for the table's dagger.
    - val_rows: one <base>_ValLR row per selection, a copy of the chosen row with its lr in 'Selected_LR'; goes to the table and the figure.
    - fallback_rows: the default-lr rows standing in for unfinished sweeps, also named <base>_ValLR so they keep its marker, color and legend entry; figure only.
    - status: {(Dataset, swept model): (kind, text)} for every requested model, where kind is 'val', 'default', 'single' or 'missing' and text says which lr the figure shows; for report_sweep_selection.

    `plot_rows`: summarize_model's plot rows of every model.
    `n_required`: the number of seeds a model needs to count as complete: an int, or a {Dataset: int} dict when sizes have different seed counts.
    `requested`: the lrs asked for, from requested_sweeps.
    `partial_default`: if the sweep is unfinished, use the default lr even if it has only some of its seeds (for a figure that fills in as runs finish).
    """
    def _req(ds):
        return n_required[ds] if isinstance(n_required, dict) else n_required

    rows = {(r["Dataset"], r["Model_Name"]): r for r in plot_rows}
    complete = {(ds, m) for (ds, m), r in rows.items() if r["n_indices"] == _req(ds)}

    selected, val_rows, fallback_rows, status = {}, [], [], {}
    for (ds, base), names in requested.items():
        req = _req(ds)
        names = sorted(names, key=lambda n: float(sweep_lr(n)))
        seeds = {n: rows[(ds, n)]["n_indices"] if (ds, n) in rows else 0 for n in names}
        if len(names) < 2:
            only = names[0]
            if seeds[only] == 0:
                status[(ds, base)] = ("missing", f"not shown: lr {sweep_lr(only)}, the only lr requested, has no results")
            else:
                note = "" if seeds[only] == req else f", {seeds[only]}/{req} seeds"
                status[(ds, base)] = ("single", f"lr {sweep_lr(only)}, the only lr requested (no sweep){note}")
            continue
        val_name = base + VAL_SELECTED_SUFFIX
        if all((ds, n) in complete for n in names):
            best = min((rows[(ds, n)] for n in names),
                       key=lambda r: (r["Mean Val MSE"], float(sweep_lr(r["Model_Name"]))))
            selected[(ds, base)] = best["Model_Name"]
            val_rows.append({**best, "Model": f"{ds}+{val_name}", "Model_Name": val_name,
                             "Selected_LR": sweep_lr(best["Model_Name"])})
            status[(ds, base)] = ("val", f"val-selected lr {sweep_lr(best['Model_Name'])}, "
                                         f"chosen from {', '.join(sweep_lr(n) for n in names)}")
            continue
        unfinished = ", ".join(f"{sweep_lr(n)} has {seeds[n]}/{req} seeds"
                               for n in names if (ds, n) not in complete)
        default = next((n for n in names if _is_default_lr(n, base)), None)
        if default is not None and ((ds, default) in complete or (partial_default and seeds[default] > 0)):
            fallback_rows.append({**rows[(ds, default)], "Model": f"{ds}+{val_name}",
                                  "Model_Name": val_name, "Selected_LR": sweep_lr(default)})
            status[(ds, base)] = ("default", f"DEFAULT lr {sweep_lr(default)} ({seeds[default]}/{req} seeds), "
                                             f"since the sweep is unfinished ({unfinished})")
        else:
            status[(ds, base)] = ("missing", f"not shown: the sweep is unfinished ({unfinished}) and the default lr is not complete")
    return selected, val_rows, fallback_rows, status


def report_sweep_selection(status, problems_only=False):
    """Prints which lr the figure shows for each lr-swept model at each dataset size, and warns if any size shows no val-selected lr.

    Returns nothing; the summary goes to stdout and the warning through warnings.warn, so that it stands out in a notebook.

    The legend names a swept model without its lr, so this is where a default-lr stand-in or a missing point becomes visible.

    `status`: from select_sweep_lr.
    `problems_only`: print only the sizes that show no val-selected lr.
    """
    for base, sweep in LR_SWEEPS.items():
        entries = sorted(((ds, kind, text) for (ds, b), (kind, text) in status.items() if b == base),
                         key=lambda e: int(re.search(r'(\d+)$', e[0]).group(1)))
        if problems_only:
            entries = [e for e in entries if e[1] in ("default", "missing")]
        if not entries:
            continue
        print(f"{sweep['name']} in the figure:")
        for ds, _, text in entries:
            print(f"  N = {pretty_dataset_label(ds)}: {text}")
        problems = [pretty_dataset_label(ds) for ds, kind, _ in entries if kind in ("default", "missing")]
        if problems:
            warnings.warn(f"{sweep['name']}: the figure shows no val-selected lr at N = {', '.join(problems)}; "
                          f"see the lines printed above.", stacklevel=2)


def compute_test_label_variance_from_labels(labels_npy_path):
    """Computes Var(y_test), the R^2 denominator (R^2 = 1 - MSE / Var(y_test)).

    Returns the variance as a float.

    `labels_npy_path`: the small .npy of test-split targets written by `data.py r2-labels`, so R^2 needs no raw dataset.
    """
    return float(np.var(np.load(labels_npy_path).ravel()))


def load_pooled_predictions(repo_root, target_columns, dataset_size, target_model, run_idxs, task=DEFAULT_TASK):
    """Loads the shared-test predictions of several runs of one model and stacks them.

    Returns (prediction, truth), 1-D arrays in raw target units, len(run_idxs) * 2,000 long; raises FileNotFoundError naming every run without predictions, so a missing seed never shrinks the pool silently.

    `repo_root`, `target_columns`, `dataset_size`, `target_model`, `task`: locate the model folder, as in get_run_dir.
    `run_idxs`: the runs (seeds) to stack.
    """
    stats_path = get_target_stats_path(repo_root, target_columns, dataset_size, task)
    preds, truths, missing = [], [], []
    for idx in run_idxs:
        run_dir = get_run_dir(repo_root, target_columns, dataset_size, target_model, idx, task)
        loaded = load_predictions(run_dir, EVAL_DATASET_SIZE, stats_path)
        if loaded is None:
            missing.append(str(run_dir))
            continue
        preds.append(loaded[0])
        truths.append(loaded[1])
    if missing:
        raise FileNotFoundError("No shared-test predictions in: " + ", ".join(missing))
    return np.concatenate(preds), np.concatenate(truths)


# ---------------------------------------------------------------------------
# Outputs: the LaTeX table, the figures' data and build_table
# ---------------------------------------------------------------------------

def generate_latex_table(df, r2_reference_var, save_path=None, selected_lr=None):
    """Makes the appendix R^2 table: one row per model, one column per dataset size, the best mean per column in bold.

    Returns (latex_str, display_df, best_mask); the last two hold the same table as DataFrames, for showing it in the notebook; (None, None, None) if df is empty.

    Cells are "mean ± total", the figure's outer error bar; the bootstrap-only part is left out (it stays in the CSV and `results.py print --compact`).
    The LaTeX is a bare tabular (booktabs rules, no table float or caption), so the paper adds its own caption and label.

    `df`: plot rows of every model, including the val-selected rows.
    `r2_reference_var`: Var(y_test), to turn MSE into R^2.
    `save_path`: the .tex path to write, or None.
    `selected_lr`: {(Dataset, swept model): Model_Name} from select_sweep_lr; that lr gets a dagger.
    """
    if df.empty:
        return None, None, None

    # R^2 is affine in MSE, so the mean and the error convert directly, as in plotting.generate_scatter_plot.
    tidy = pd.DataFrame({
        "model": df["Model_Name"],
        "dataset": df["Dataset"],
        "r2": 1.0 - df["Mean Test MSE"] / r2_reference_var,
        "err": df["Std Test MSE"] / r2_reference_var,
    })

    # Rows follow the figure's legend order (category, then rank), so table and figure read side by side.
    # Sorted here rather than with build_model_styles, which also assigns colors and has too few baseline colors for all the lr rows.
    def _order_key(m):
        cat = categorize_model(m)
        return CATEGORY_ORDER.index(cat), _rank(m, _RANK_TABLES[cat])
    model_order = sorted(tidy["model"].unique(), key=_order_key)
    ds_order = sorted(tidy["dataset"].unique(),
                      key=lambda k: int(re.search(r'(\d+)$', k).group(1)))
    best_r2 = {ds: tidy.loc[tidy["dataset"] == ds, "r2"].max() for ds in ds_order}

    col_labels = [pretty_dataset_label(ds) for ds in ds_order]
    # At full size the table is wider than NeurIPS's single-column \textwidth, so a group shrinks the font and the column padding.
    # Delete the two brace lines to get the plain tabular back.
    lines = [r"{\setlength{\tabcolsep}{4pt}\small",
             r"\begin{tabular}{l" + "c" * len(ds_order) + "}", r"\toprule",
             " & ".join(["Model"] + col_labels) + r" \\"]

    def _sweep_group(m):
        """The LR_SWEEPS key of a per-lr or val-selected row ('DeepSets_ValLR' -> 'DeepSets'), else None."""
        return sweep_base(m[:-len(VAL_SELECTED_SUFFIX)] if m.endswith(VAL_SELECTED_SUFFIX) else m)

    display_rows, mask_rows, row_labels = [], [], []
    prev_category = prev_group = None
    for model in model_order:
        category, group = categorize_model(model), _sweep_group(model)
        # A \midrule between categories, and a lighter \cmidrule around each lr sweep's rows inside one.
        if category != prev_category:
            lines.append(r"\midrule")
        elif group != prev_group and (group or prev_group):
            lines.append(rf"\cmidrule(lr){{1-{len(ds_order) + 1}}}")
        prev_category, prev_group = category, group

        cells, plain_cells, mask_cells = [], [], []
        for ds in ds_order:
            match = tidy[(tidy["model"] == model) & (tidy["dataset"] == ds)]
            if match.empty:
                cells.append("--")
                plain_cells.append("--")
                mask_cells.append(False)
                continue
            row = match.iloc[0]
            is_best = bool(np.isclose(row["r2"], best_r2[ds]))
            is_selected = bool(selected_lr) and selected_lr.get((ds, sweep_base(model))) == model
            body = f"{row['r2']:.3f} \\pm {row['err']:.3f}"
            math = f"\\mathbf{{{body}}}" if is_best else body
            cells.append(f"${math}^\\dagger$" if is_selected else f"${math}$")
            plain_cells.append(f"{row['r2']:.3f} ± {row['err']:.3f}"
                               + (" †" if is_selected else ""))
            mask_cells.append(is_best)

        label = pretty_model_name(model, table=True)
        lines.append(" & ".join([label] + cells) + r" \\")
        row_labels.append(label)
        display_rows.append(plain_cells)
        mask_rows.append(mask_cells)

    lines += [r"\bottomrule", r"\end{tabular}", "}"]
    if selected_lr:
        # The tabular has no caption, so this LaTeX comment reminds the paper's caption to explain the dagger.
        lines.append("% dagger: in each lr sweep, the lr with the lowest mean best-val loss at this size.")
    latex_str = "\n".join(lines) + "\n"

    display_df = pd.DataFrame(display_rows, index=row_labels, columns=col_labels)
    best_mask = pd.DataFrame(mask_rows, index=row_labels, columns=col_labels)
    display_df.index.name = "Model"
    best_mask.index.name = "Model"

    if save_path:
        with open(save_path, "w") as fh:
            fh.write(latex_str)
        print(f"Saved LaTeX table -> {save_path}")

    return latex_str, display_df, best_mask


def _draw_scatter(rows, save_plot_path, r2_reference_var, r2_ymin, columns):
    """Draws the main figure from plot rows with plotting.generate_scatter_plot, which gets the models' styles and names from the registry.

    Returns nothing; does nothing if rows is empty; raises ValueError if a row's dataset has no column.

    `rows`: plot rows (from summarize_model and select_sweep_lr), one per model and size.
    `save_plot_path`, `r2_reference_var`, `r2_ymin`, `columns`: as in plotting.generate_scatter_plot.
    """
    df = pd.DataFrame(rows)
    if df.empty:
        return
    if columns is not None:
        missing = set(df['Dataset']) - set(columns)
        if missing:
            raise ValueError(f"columns has no column for {sorted(missing)}")
    models = df['Model_Name'].unique()
    # Every model goes in, the scratch reference too, so that no color depends on how scratch is drawn.
    styles = build_model_styles(models)
    # OmniLearned scratch (the val-selected lr if swept) is the reference every pretraining is compared with, so it is a band across each size rather than a point.
    scratch_ref = next((m for m in (VAL_SELECTED_SCRATCH_MODEL, SCRATCH_MODEL) if m in models), None)
    plotting.generate_scatter_plot(df, save_plot_path, r2_reference_var, styles, scratch_ref,
                                   pretty_model_name, pretty_dataset_label, r2_ymin=r2_ymin, columns=columns)


def _residual_panels(model_list, residual_models, residual_sizes, scatter_models, selected_lr, fallback_rows,
                     requested, repo_root, indices, task):
    """Collects the residual figure's data: for each size, each requested model's pooled predictions at the main figure's runs, with its main-figure label and color.

    Returns plotting.generate_residual_plot's panels; raises ValueError for a model or size the main figure does not show, and FileNotFoundError for a run without predictions.

    A swept model (LR_SWEEPS) is asked for by its base name and takes the lr that the main figure shows at that size.
    OmniLearned scratch is drawn in the grey of its band in the main figure, with the baseline marker, and every other model in its main-figure color and marker.

    `model_list`: build_table's list of (target_columns, dataset_size, folder name, display name).
    `residual_models`: the display names to draw, in legend order, e.g. ['OmniLearned_Scratch', 'OmniCosmos_Quijote'].
    `residual_sizes`: the dataset sizes, one panel each, top to bottom, e.g. [40, 100].
    `scatter_models`: the main figure's Model_Names, for its colors.
    `selected_lr`, `fallback_rows`: from select_sweep_lr, for the lr each swept model shows.
    `requested`: from requested_sweeps.
    `repo_root`, `indices`, `task`: as in build_table.
    """
    styles = {m: (marker, color) for m, marker, color in build_model_styles(scatter_models)}
    folder_of = {(size, display or folder): (target_columns, folder)
                 for target_columns, size, folder, display in model_list}
    fallback = {(r["Dataset"], sweep_base(r["Model_Name"][:-len(VAL_SELECTED_SUFFIX)])) for r in fallback_rows}

    panels = []
    for size in residual_sizes:
        columns = {target_columns for target_columns, s, _, _ in model_list if s == size}
        if len(columns) != 1:
            raise ValueError(f"Residual figure: N = {size} needs exactly one target_columns in model_list, found {sorted(columns)}")
        ds_key = dataset_key(columns.pop(), size, task)

        models, n_seeds = [], 0
        for name in residual_models:
            base = sweep_base(name)
            # A swept model shows one lr per size in the main figure: the val-selected one, or the default while the sweep is unfinished.
            if base is not None and len(requested.get((ds_key, base), ())) > 1:
                scatter_name = base + VAL_SELECTED_SUFFIX
                chosen = selected_lr.get((ds_key, base))
                if chosen is None and (ds_key, base) in fallback:
                    chosen = next(n for n in requested[(ds_key, base)] if _is_default_lr(n, base))
            else:
                scatter_name = chosen = name
            if chosen is None or scatter_name not in styles or (size, chosen) not in folder_of:
                raise ValueError(f"Residual figure: {name} has no point in the main figure at N = {pretty_dataset_label(ds_key)}")

            target_columns, folder = folder_of[(size, chosen)]
            ds_indices = indices[size] if isinstance(indices, dict) else indices
            run_idxs = [0] if folder.lower() in SINGLE_RUN_MODELS else list(ds_indices)
            prediction, truth = load_pooled_predictions(repo_root, target_columns, size, folder, run_idxs, task)
            n_seeds = max(n_seeds, len(run_idxs))

            if scatter_name in (VAL_SELECTED_SCRATCH_MODEL, SCRATCH_MODEL):
                marker, color = CATEGORY_STYLE['baseline']['marker'], plotting.SCRATCH_LINE_GREY
            else:
                marker, color = styles[scatter_name]
            models.append((pretty_model_name(scatter_name), color, marker, prediction, truth))

        panels.append((f"N = {pretty_dataset_label(ds_key)} ({n_seeds} seed{'s' if n_seeds > 1 else ''})", models))
    return panels


def build_table(model_list, repo_root, epochs, indices, r2_reference_var, save_csv=None, save_scatter=None, save_latex=None, return_table_frames=False, test_csv_name="results/loss_history.csv", r2_ymin=0.0, error_column=None, combine_errors=False, task=DEFAULT_TASK,
                save_residual=None, save_log_residual=None, residual_models=(), residual_sizes=(40, 100), residual_bins=9,
                figure_sizes=None, partial_sweeps=False):
    """Builds the CSV, the main figure, the appendix table and optionally the residual figure from a list of models; the notebook's entry point.

    Returns df_out, the CSV table (empty if no run has a result); with return_table_frames, (df_out, table_df, best_mask).

    `model_list`: (target_columns, dataset_size, folder name, display name) tuples, one per model and size.
    `repo_root`: the repo root, where the experiment folders are.
    `epochs`: the epoch cutoff for picking the best-val row (see load_one_run).
    `indices`: the run indices (seeds) to aggregate, or a {dataset_size: indices} dict when sizes have different seed counts.
    `r2_reference_var`: Var(y_test), to turn MSE into R^2.
    `save_csv`, `save_scatter`, `save_latex`: output paths; None skips that output.
    `return_table_frames`: also return the table as DataFrames, for showing it in the notebook.
    `test_csv_name`, `error_column`, `combine_errors`, `task`: passed to summarize_model.
    `r2_ymin`: the bottom of the figure's y-axis.
    `save_residual`: the PNG path of the relative mass error figure, in percent (see plotting.generate_residual_plot); None skips it.
    `save_log_residual`: the PNG path of the log residual figure, in dex; None skips it.
    `residual_models`: the two residual figures' models, by display name, in legend order; a swept model by its base name, e.g. 'OmniLearned_Scratch', takes the lr the main figure shows.
    `residual_sizes`: their dataset sizes, one panel each, top to bottom.
    `residual_bins`: their number of equal-width true-mass bins.
    `partial_sweeps`: passed to select_sweep_lr as partial_default.
    `figure_sizes`: the dataset sizes of the main figure's columns, e.g. [40, 100, 300, 1000]; a size without results stays an empty column. None draws only the sizes with results.
    """
    if (save_residual or save_log_residual) and not residual_models:
        raise ValueError("save_residual and save_log_residual need residual_models")
    display_rows = []
    plot_rows = []
    n_required = {}
    incomplete = []

    for target_columns, dataset_size, target_model, display_name in model_list:
        ds_indices = indices[dataset_size] if isinstance(indices, dict) else indices
        ds_key = dataset_key(target_columns, dataset_size, task)
        n_required[ds_key] = len(ds_indices)
        result_display, result_plot = summarize_model(
            repo_root,
            target_columns,
            dataset_size,
            target_model,
            ds_indices,
            epochs,
            display_name=display_name,
            test_csv_name=test_csv_name,
            error_column=error_column,
            combine_errors=combine_errors,
            task=task,
        )
        if result_display:
            display_rows.append(result_display)
            plot_rows.append(result_plot)
        name = display_name or target_model
        if target_model.lower() not in SINGLE_RUN_MODELS and sweep_base(name) is None:
            n_found = result_plot["n_indices"] if result_plot else 0
            if n_found < len(ds_indices):
                incomplete.append(f"{ds_key}+{name} ({n_found}/{len(ds_indices)} seeds)")

    if not display_rows:
        print("No valid results found (check paths / run_idx).")
        return (pd.DataFrame(), None, None) if return_table_frames else pd.DataFrame()

    if incomplete:
        warnings.warn("Incomplete seeds for non-swept model(s): " + ", ".join(incomplete), stacklevel=2)

    df = pd.DataFrame(display_rows)
    df = df.sort_values("_sort", ascending=True).reset_index(drop=True)
    df_out = df.drop(columns=["_sort"])

    if save_csv:
        df_out.to_csv(save_csv, index=False)
        print(f"Saved CSV -> {save_csv}")

    # lr sweeps: the table lists every lr, the figure one point per size (select_sweep_lr).
    requested = requested_sweeps(model_list, task)
    selected_lr, val_selected_rows, fallback_rows, sweep_status = select_sweep_lr(plot_rows, n_required, requested,
                                                                                       partial_default=partial_sweeps)
    report_sweep_selection(sweep_status)
    swept = {key for key, names in requested.items() if len(names) > 1}

    def _in_scatter(row):
        """False for a per-lr row of a sweep, which the figure replaces with the <base>_ValLR point."""
        base = sweep_base(row["Model_Name"])
        return base is None or (row["Dataset"], base) not in swept
    scatter_rows = [r for r in plot_rows if _in_scatter(r)] + val_selected_rows + fallback_rows

    # Appendix table (R^2, models x dataset sizes)
    table_df = best_mask = None
    if save_latex or return_table_frames:
        _, table_df, best_mask = generate_latex_table(
            pd.DataFrame(plot_rows + val_selected_rows), r2_reference_var,
            save_path=save_latex, selected_lr=selected_lr)

    # Main figure: R^2 per model and dataset size
    if save_scatter:
        columns = None
        if figure_sizes is not None:
            columns = [dataset_key(model_list[0][0], size, task) for size in figure_sizes]
        _draw_scatter(scatter_rows, save_scatter, r2_reference_var, r2_ymin, columns)

    # Residual figures: relative mass error and log residual against true mass for a few models, pooled over the main figure's runs.
    # Both read the same predictions, which are loaded once.
    if save_residual or save_log_residual:
        panels = _residual_panels(model_list, residual_models, residual_sizes,
                                  {r["Model_Name"] for r in scatter_rows}, selected_lr, fallback_rows,
                                  requested, repo_root, indices, task)
        if save_residual:
            plotting.generate_residual_plot(panels, save_residual, quantity='relative', n_bins=residual_bins)
        if save_log_residual:
            plotting.generate_residual_plot(panels, save_log_residual, quantity='log', n_bins=residual_bins)

    # In case the notebook wants to display the table, return the DataFrame and the best-mask DataFrame as well.
    if return_table_frames:
        return df_out, table_df, best_mask
    return df_out


# ---------------------------------------------------------------------------
# `print`: the R^2 of runs in the terminal
# ---------------------------------------------------------------------------

PRINT_DESCRIPTION = """Prints the shared-test R^2 of each run, plus an "R2 ± total (bootstrap)" summary per model, the same numbers as the appendix table for the same runs.

    python src/results.py print SIZE:MODEL[:RUNS] [SIZE:MODEL[:RUNS] ...]

    python src/results.py print \\
        300:omnilearned_scratch \\
        300:omnilearned_proxy_gaussian_ball_finetune:0,1,2 \\
        300:eigenvalue_regression:0

MODEL is the on-disk folder name; RUNS defaults to the figure's runs at that SIZE (FIGURE_RUNS: 0-9 at 40 and 100, 0-2 at 300 and 1000; 0 for eigenvalue_regression and average).
Each run needs its shared-test evaluation and bootstrap; a missing file is an error, not a skipped run.
--task picks the runs (prog_mass_ or subhalo_<target_columns>_<size>/).
R^2 = 1 - MSE / Var(y_test), with Var(y_test) from the true targets that the runs store with their shared-test predictions, as in `fig1`.
--compact prints only the summary, one line per model (N = training streams, 3/5 of SIZE; readable model names), with the same numbers.
--sort_r2 then orders each N's lines by mean R2, highest first, instead of the command order.

    python src/results.py print --table

prints the appendix table in plain text instead, and takes no SIZE:MODEL: every model of the paper's figure and table (rows) at every size (columns), "R2 ± total", with * on the best mean of each column and † on the lr chosen by validation loss in each lr sweep (OmniLearned scratch and DeepSets).
"""

# The bootstrap CSV has one pre-selected row, so no epoch cutoff is needed.
NO_EPOCH_CUTOFF = 10**9

# What each task regresses, for the --compact header (both tasks take the same input).
_TASK_INPUT = "stream particle xyz (4000 per stream)"
_TASK_TARGETS = {
    "prog_mass": "log10 mass of the stream's progenitor",
    "subhalo": "log10 M(<10 pc) of the subhalo that perturbed the stream",
}


def display_name(folder):
    """Gives the readable `print --compact` name of a model folder.

    Returns e.g. 'Cube' for omnilearned_proxy_cube_finetune and 'OmniLearned (Scratch), lr 1e-4, 50 ep' for omnilearned_scratch_lr1e-4_ep50; a folder it does not know, as is.

    `folder`: the on-disk model folder name.
    """
    base, lr, epochs = re.fullmatch(r"(.+?)(?:_lr([0-9.e-]+))?(?:_ep(\d+))?", folder).groups()
    if base not in FOLDER_NAMES:
        return folder
    name = FOLDER_NAMES[base]
    if sweep_base(base) is not None:
        lr = lr or LR_SWEEPS[sweep_base(base)]["default_lr"]
    if base == "omnilearned_scratch":
        epochs = epochs or SCRATCH_DEFAULT_EPOCHS
    details = ([f"lr {lr}"] if lr else []) + ([f"{epochs} ep"] if epochs else [])
    return ", ".join([name] + details)


def figure_runs(model, size):
    """Gives the runs the figure and table use for one model at one size.

    Returns a list of run indices, e.g. [0, ..., 9] for omnilearned_scratch at 40 and [0] for eigenvalue_regression; exits if the size has no entry in FIGURE_RUNS.

    `model`: the on-disk model folder name.
    `size`: the dataset size.
    """
    if model in SINGLE_RUN_MODELS:
        return [0]
    if size not in FIGURE_RUNS:
        raise SystemExit(f"No default RUNS for size {size} (FIGURE_RUNS has {', '.join(map(str, FIGURE_RUNS))}); "
                         f"give them as SIZE:MODEL:RUNS")
    return list(FIGURE_RUNS[size])


def parse_spec(spec):
    """Parses one SIZE:MODEL[:RUNS] argument.

    Returns (size, model folder, run indices), the figure's runs at that size (figure_runs) if not given; exits with a message on a malformed spec.

    `spec`: e.g. '300:omnilearned_scratch:0,1,2'.
    """
    parts = spec.split(":")
    if len(parts) not in (2, 3) or not all(parts[:2]):
        raise SystemExit(f"Bad spec '{spec}': expected SIZE:MODEL[:RUNS], e.g. 300:omnilearned_scratch:0,1,2")
    size = validate_dataset_size(parts[0])
    if len(parts) == 2:
        runs = figure_runs(parts[1], size)
    else:
        try:
            runs = [int(r) for r in parts[2].split(",")]
        except ValueError:
            raise SystemExit(f"Bad RUNS in '{spec}': expected comma-separated integers, e.g. 3,4,5")
    return size, parts[1], runs


def best_epoch(run_files):
    """Finds a run's best-val epoch: the one row of its shared-test loss_history.csv with a Test_Loss, which is filled only on the best-val row.

    Returns (best-val epoch, total epochs); None if the run has no training curve (one epoch, as for eigenvalue_regression); exits if there is not exactly one such row.

    `run_files`: the run's files, from required_files.
    """
    # utf-8-sig strips the BOM that OmniLearned CSVs start with.
    n_epochs = len(pd.read_csv(run_files["train"], encoding="utf-8-sig"))
    if n_epochs <= 1:
        return None
    df = pd.read_csv(run_files["shared"], encoding="utf-8-sig")
    hit = df[df["Test_Loss"].notna()]
    if len(hit) != 1:
        raise SystemExit(f"Expected exactly one row with Test_Loss in {run_files['shared']}, found {len(hit)}")
    return int(hit["Epoch"].iloc[0]), n_epochs


def required_files(target_columns, size, model, idx, task):
    """Lists the files `print` reads for one run.

    Returns {'train': results/loss_history.csv, 'shared': shared_test<N>/loss_history.csv, 'bootstrap': shared_test<N>/bootstrap.csv}, as paths in the run dir.

    `target_columns`, `size`, `model`, `idx`, `task`: pick the run dir.
    """
    shared_dir = get_shared_test_dir(REPO_ROOT, target_columns, size, model, idx, task=task)
    return {"train": get_loss_history_csv_path(REPO_ROOT, target_columns, size, model, idx, task=task),
            "shared": shared_dir / SHARED_TEST_CSV, "bootstrap": shared_dir / BOOTSTRAP_CSV}


def report(target_columns, size, model, runs, var, task, compact_width=None):
    """Prints the R^2 of each run of one model at one size, then its "R2 ± total (bootstrap)" summary from the same summarize_model call as the appendix table.

    Returns nothing; with compact_width it prints nothing and returns (mean R2, summary line) instead; exits if the model folder or a run's file is missing.

    `target_columns`, `size`, `model`, `task`: pick the model folder.
    `runs`: the run indices.
    `var`: Var(y_test), to turn MSE into R^2.
    `compact_width`: for --compact, the width the model name is padded to; None prints the full report.
    """
    model_dir = get_model_dir(REPO_ROOT, target_columns, size, model, task)
    if not model_dir.is_dir():
        raise SystemExit(f"Model folder not found: {model_dir}")

    compact = compact_width is not None
    files = {idx: required_files(target_columns, size, model, idx, task) for idx in runs}
    # The training curve only supplies the best-val epoch, which compact mode does not print, so compact mode does not require it (the subhalo non-ML baselines have none).
    missing = [str(p) for f in files.values() for name, p in f.items()
               if not p.exists() and not (compact and name == "train")]
    if missing:
        raise SystemExit("Missing file(s) -- check the run indices, or run the shared-test "
                         "evaluation / bootstrap for these runs first:\n  " + "\n  ".join(missing))

    if not compact:
        print(f"{dataset_key(target_columns, size, task)} / {model}   ({shared_test_dirname()})")
    r2_values = []
    for idx in runs:
        _, mse, boot = load_one_run(str(files[idx]["bootstrap"]), NO_EPOCH_CUTOFF,
                                    error_column="Test_Loss_Bootstrap_Std")
        r2 = 1.0 - mse / var
        r2_values.append(r2)
        if compact:
            continue
        ep = best_epoch(files[idx])
        ep_str = f"{ep[0]:>3}/{ep[1]:<3}" if ep else "   —   "
        print(f"  run_{idx}: best-val epoch {ep_str}  R2 {r2:.3f}   (bootstrap {boot / var:.3f})")

    # Same call as the appendix table: total is the standard error of the mean over runs and the mean bootstrap std added in quadrature.
    _, row = summarize_model(REPO_ROOT, target_columns, size, model, runs, NO_EPOCH_CUTOFF,
                             test_csv_name=f"{shared_test_dirname()}/{BOOTSTRAP_CSV}",
                             error_column="Test_Loss_Bootstrap_Std", combine_errors=True, task=task)
    mean_r2 = 1.0 - row["Mean Test MSE"] / var
    total = row["Std Test MSE"] / var
    # A single run has no cross-run term (and no Stat Std column), so its bootstrap std is the total.
    boot_mean = row.get("Stat Std Test MSE", row["Std Test MSE"]) / var
    if compact:
        return mean_r2, (f"{split_bounds(size)[0]:>5}  {display_name(model):<{compact_width}}  "
                         f"{mean_r2:6.3f} ± {total:.3f} ({boot_mean:.3f})  "
                         f"{min(r2_values):6.3f}  {max(r2_values):6.3f}  {len(runs)}")
    print(f"  R2 = {mean_r2:.3f} ± {total:.3f} ({boot_mean:.3f})   "
          f"min {min(r2_values):.3f}   max {max(r2_values):.3f}   (n={len(runs)})")


def print_table(target_columns, var, task):
    """Prints the appendix table in plain text: the same numbers, with * for the bold best mean and † for the dagger.

    Returns nothing.

    `target_columns`: the experiment folders' input columns, e.g. 3d_x_y_z.
    `var`: Var(y_test), to turn MSE into R^2.
    `task`: 'prog_mass' or 'subhalo'.
    """
    model_list = [(target_columns, size, folder, folder) for size in PAPER_SIZES
                  for folder, _ in TABLE_MODELS if folder not in _VAL_SELECTED_FOLDERS]
    rows = []  # plot rows of summarize_model, for select_sweep_lr
    for _, size, folder, _ in model_list:
        _, row = summarize_model(REPO_ROOT, target_columns, size, folder, figure_runs(folder, size), NO_EPOCH_CUTOFF,
                                 display_name=folder,
                                 test_csv_name=f"{shared_test_dirname()}/{BOOTSTRAP_CSV}",
                                 error_column="Test_Loss_Bootstrap_Std", combine_errors=True, task=task)
        if row is not None:
            rows.append({**row, "folder": folder, "size": size,
                         "r2": 1.0 - row["Mean Test MSE"] / var, "total": row["Std Test MSE"] / var})
    n_required = {dataset_key(target_columns, size, task): len(FIGURE_RUNS[size]) for size in PAPER_SIZES}
    selected, val_rows, _, status = select_sweep_lr(rows, n_required, requested_sweeps(model_list, task))
    report_sweep_selection(status, problems_only=True)
    best = {size: max(r["r2"] for r in rows if r["size"] == size) for size in PAPER_SIZES}
    cell = {(r["folder"], r["size"]): f"{r['r2']:.3f} ± {r['total']:.3f}"
            + ("*" if r["r2"] == best[r["size"]] else "")
            + ("†" if selected.get((r["Dataset"], sweep_base(r["Model_Name"]))) == r["Model_Name"] else "")
            for r in rows}
    # A val-selected row repeats the chosen lr's numbers (copied rows keep their size/r2/total).
    cell.update({(r["Model_Name"].lower(), r["size"]): f"{r['r2']:.3f} ± {r['total']:.3f}"
                 + ("*" if r["r2"] == best[r["size"]] else "")
                 for r in val_rows})

    width = max(len(name) for _, name in TABLE_MODELS)
    print(f"task: {task} | R2 ± total on {shared_test_dirname()} | "
          f"* best mean per column, † the lr with the lowest mean best-val loss in each lr sweep")
    print("seeds: " + " | ".join(f"N = {split_bounds(size)[0]}: {min(runs)}-{max(runs)}" for size, runs in FIGURE_RUNS.items())
          + " (eigenvalue_regression: run 0 only)")
    print(f"{'model':<{width}}" + "".join(f"  {'N = ' + str(split_bounds(size)[0]):<15}" for size in PAPER_SIZES))
    for folder, name in TABLE_MODELS:
        print(f"{name:<{width}}" + "".join(f"  {cell.get((folder, size), '--'):<15}" for size in PAPER_SIZES))


def run_print(args, parser):
    """Prints the per-run report, the --compact summary or the --table.

    Returns nothing.

    `args`: the parsed `print` command line.
    `parser`: the `print` subparser, for its usage errors.
    """
    if args.table and (args.specs or args.compact or args.sort_r2):
        parser.error("--table prints the whole table: it takes no SIZE:MODEL, --compact or --sort_r2")
    if not args.table and not args.specs:
        parser.error("give SIZE:MODEL[:RUNS] specs, or --table")
    if args.sort_r2 and not args.compact:
        parser.error("--sort_r2 needs --compact")

    # Var(y_test) comes from the true targets the runs store with their shared-test predictions, as in `fig1`.
    # The label file reproduce_paper_results/<task>_labels_10000_test.npy holds the test targets of the paper's
    # dataset, from before the SMHM fix, so it fits the paper's runs (the notebook) but not the runs in runs/.
    if args.table:
        model_list = [(args.target_columns, size, folder, folder) for size in PAPER_SIZES
                      for folder, _ in TABLE_MODELS if folder not in _VAL_SELECTED_FOLDERS]
        var = test_label_variance(model_list, FIGURE_RUNS, args.task)
        print_table(args.target_columns, var, args.task)
        return
    specs = [parse_spec(s) for s in args.specs]
    var = test_label_variance([(args.target_columns, size, model, model) for size, model, _ in specs],
                              sorted({r for _, _, runs in specs for r in runs}), args.task)
    if args.compact:
        width = max(len(display_name(model)) for _, model, _ in specs)
        rows = [(size, *report(args.target_columns, size, model, runs, var, args.task, compact_width=width))
                for size, model, runs in specs]
        print(f"task: {args.task} | input: {_TASK_INPUT} | "
              f"target: {TASKS[args.task]['label_key']} = {_TASK_TARGETS[args.task]}")
        print(f"[{TASKS[args.task]['dir_prefix']}{args.target_columns}_<SIZE>, {shared_test_dirname()}]")
        print(f"{'N':>5}  {'model':<{width}}  {'R2':>6} ± total (bootstrap)  {'min':>6}  {'max':>6}  n")
        # One block per run of consecutive specs with the same N, separated by a blank line.
        for i, (_, block) in enumerate(itertools.groupby(rows, key=lambda row: row[0])):
            block = list(block)
            if args.sort_r2:
                block.sort(key=lambda row: row[1], reverse=True)
            if i:
                print()
            for _, _, line in block:
                print(line)
        return
    for i, (size, model, runs) in enumerate(specs):
        if i:
            print()
        report(args.target_columns, size, model, runs, var, args.task)


# ---------------------------------------------------------------------------
# `fig1`: Figure 1 of the reproduction
# ---------------------------------------------------------------------------

FIG1_DESCRIPTION = """Makes Figure 1 of the paper (arXiv 2611.36663) from the runs in runs/, under figures/.

It uses the same code and layout as reproduce_paper_results/reproduce_main_figure.ipynb, which draws the paper's figure from paper_runs.tar.gz, with three differences:
- The R^2 reference variance Var(y_test) comes from the true targets (pid) that the runs store with their shared-test predictions, not from a label file, because the SMHM fix changed the 10k dataset. Every run must have the same test targets.
- Unfinished models are drawn from the seeds that exist. An unfinished lr sweep is drawn at its default lr; the printed summary says which.
- All four columns are always drawn; a size without runs stays an empty column.
A model without results is left out of the figure, with a warning, so the figure fills in as runs finish.

Needs LaTeX on PATH (module load texlive/2024).

    python src/results.py fig1
"""


def test_label_variance(model_list, seeds, task=DEFAULT_TASK):
    """Computes Var(y_test), the R^2 denominator, from the true targets (pid) that the runs store with their shared-test predictions, in raw units.

    Returns the variance as a float. Raises FileNotFoundError if no run has predictions yet, and ValueError if two runs have different test targets.

    `model_list`: (target_columns, dataset_size, folder, display name) tuples, as for build_table.
    `seeds`: the run indices to look in, or a {dataset_size: indices} dict.
    `task`: 'prog_mass' or 'subhalo', the experiment folder prefix.
    """
    reference, reference_path = None, None
    for target_columns, size, folder, _ in model_list:
        stats_path = get_target_stats_path(REPO_ROOT, target_columns, size, task)
        for seed in (seeds[size] if isinstance(seeds, dict) else seeds):
            run_dir = get_run_dir(REPO_ROOT, target_columns, size, folder, seed, task)
            loaded = load_predictions(run_dir, EVAL_DATASET_SIZE, stats_path)
            if loaded is None:
                continue
            pid = loaded[1].astype(np.float64)
            if reference is None:
                reference, reference_path = pid, run_dir
            elif pid.shape != reference.shape or not np.allclose(pid, reference, rtol=1e-5, atol=0):
                raise ValueError(f"Test targets differ between {reference_path} and {run_dir}: the runs were not scored on the same test set.")
    if reference is None:
        raise FileNotFoundError("No run has shared-test predictions yet, so Var(y_test) cannot be computed.")
    return float(np.var(reference))


def run_fig1(args):
    """Writes Figure 1 of the reproduction, as PNG and PDF.

    Returns nothing.

    `args`: the parsed `fig1` command line.
    """
    model_list = [("3d_x_y_z", size, folder, name) for size in PAPER_SIZES for folder, name in FIG1_MODELS]
    r2_reference_var = test_label_variance(model_list, FIG1_SEEDS)
    print(f"R^2 reference Var(y_test) = {r2_reference_var:.6f}")
    build_table(
        model_list,
        repo_root=REPO_ROOT,
        epochs=100,
        indices=FIG1_SEEDS,
        r2_reference_var=r2_reference_var,
        save_scatter=str(args.output),
        test_csv_name="shared_test10000/bootstrap.csv",
        error_column="Test_Loss_Bootstrap_Std",
        combine_errors=True,
        figure_sizes=list(PAPER_SIZES),
        partial_sweeps=True,
    )


# ---------------------------------------------------------------------------
# `fig2`: Figure 2 of the reproduction (Omega_m test R^2 on CosmoBench)
# ---------------------------------------------------------------------------

FIG2_DESCRIPTION = """Makes Figure 2 of the paper (arXiv 2611.36663) from the CosmoBench runs in runs/<dataset>_<N>/, under figures/.

Each run's score is its results/cosmo_r2.csv (src/evaluate.py cosmo-r2); the figure uses the row of --target:
Omega_m (Figure 2 of the paper, figures/fig2.png) or sigma_8 (Figure 7, appendix F, figures/fig2_sigma8.png).
A point is the mean R^2 over the seeds that exist. The total uncertainty is the standard error of the mean over seeds
and the mean bootstrap std, added in quadrature; the band is the mean bootstrap std (as in Figure 1).
All four columns of each panel are drawn; a size without runs stays an empty column.

Needs LaTeX on PATH (module load texlive/2024).

    python src/results.py fig2
    python src/results.py fig2 --target sigma_8
"""

# (folder, label, marker, color): the paper's Figure 2 models, in legend order. The scratch model is the grey band.
FIG2_SCRATCH = "omnilearned_scratch"
FIG2_MODELS = [
    (FIG2_SCRATCH, "From Scratch", "o", "0.3"),
    ("omnilearned_jet_finetune", "OmniLearned", "s", "#dc143c"),
    ("omnilearned_proxy_random_points_finetune", "Random points", "^", "#1f77b4"),
    ("omnilearned_proxy_gaussian_iso_finetune", "3D Gaussians (sym.)", "^", "#ff7f0e"),
    ("omnilearned_proxy_gaussian_aniso_finetune", "3D Gaussians (asym.)", "^", "#2ca02c"),
    ("omnilearned_proxy_sphere_shell_finetune", "Sphere Shells", "^", "#e377c2"),
    ("omnilearned_proxy_cellular_automata_finetune", "Cellular automata", "^", "#9467bd"),
    ("omnilearned_proxy_lognormal_finetune", "Log-normal", "^", "#17becf"),
    ("omnilearned_proxy_shapenet_finetune", "ShapeNet", "^", "#8c564b"),
    ("omnilearned_proxy_jetclass_finetune", "Particle Jets", "^", "#bcbd22"),
]
# (dataset, panel title, the paper's four sizes, seeds per size).
FIG2_PANELS = [
    ("camels", "CAMELS-SAM Galaxies", (48, 100, 300, 600)),
    ("quijote", "Quijote Halos", (48, 100, 1000, 19651)),
]
FIG2_SEEDS = {48: range(10), 100: range(10)}  # the paper: 10 seeds at N = 48 and 100, 3 at the larger sizes
# --target: (y-axis label, default output). The labels use the paper's notation.
FIG2_TARGETS = {
    "Omega_m": (r"$\Omega_m$ R$^2$", "figures/fig2.png"),
    "sigma_8": (r"$\sigma_8$ R$^2$", "figures/fig2_sigma8.png"),
}


def cosmo_summary(dataset, size, folder, seeds, target):
    """Aggregates the test R^2 of one target (Omega_m or sigma_8) of one CosmoBench model at one size.

    Returns a dict with r2 (mean over seeds), total, stat and n, or None if no run has a cosmo_r2.csv.
    """
    r2, boot = [], []
    for seed in seeds:
        csv = REPO_ROOT / "runs" / f"{dataset}_{size}" / folder / f"run_{seed}" / "results" / "cosmo_r2.csv"
        if not csv.exists():
            continue
        row = pd.read_csv(csv).set_index("Target").loc[target]
        r2.append(float(row["R2"]))
        boot.append(float(row["R2_Bootstrap_Std"]))
    if not r2:
        return None
    stat = float(np.mean(boot))
    sem = float(np.std(r2, ddof=1) / np.sqrt(len(r2))) if len(r2) > 1 else 0.0
    return {"r2": float(np.mean(r2)), "total": float(np.hypot(sem, stat)), "stat": stat, "n": len(r2)}


def run_fig2(args):
    """Writes Figure 2 of the reproduction, as PNG and PDF, and prints its numbers.

    Returns nothing.

    `args`: the parsed `fig2` command line.
    """
    panels = []
    for dataset, title, sizes in FIG2_PANELS:
        rows, columns = [], []
        for size in sizes:
            n_max = None
            for folder, label, _, _ in FIG2_MODELS:
                s = cosmo_summary(dataset, size, folder, FIG2_SEEDS.get(size, range(3)), args.target)
                if s is None:
                    continue
                rows.append({"N": size, "model": folder, **s})
                n_max = max(n_max or 0, s["n"])
                print(f"{args.target} {dataset:8s} N={size:<6d} {label:22s} R2 = {s['r2']:.3f} ± {s['total']:.3f} ({s['stat']:.3f})  n={s['n']}")
            columns.append((size, n_max))
        panels.append((title, columns, rows))
    labels = {folder: label for folder, label, _, _ in FIG2_MODELS}
    styles = [(folder, marker, color) for folder, _, marker, color in FIG2_MODELS]
    ylabel, default_output = FIG2_TARGETS[args.target]
    output = args.output or REPO_ROOT / default_output
    plotting.generate_cosmo_plot(panels, str(output), styles, FIG2_SCRATCH, labels.get, ylabel)


def main():
    """Parses the command line and runs the `print`, `fig1` or `fig2` subcommand.

    Returns nothing.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_print = sub.add_parser("print", description=PRINT_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter,
                             help="Print the R^2 of runs, or the appendix table")
    p_print.add_argument("specs", nargs="*", metavar="SIZE:MODEL[:RUNS]")
    p_print.add_argument("--table", action="store_true",
                         help="Print the appendix table (all models x all sizes); takes no SIZE:MODEL")
    p_print.add_argument("--target_columns", default="3d_x_y_z")
    p_print.add_argument("--task", choices=list(TASKS), default=DEFAULT_TASK)
    p_print.add_argument("--compact", action="store_true", help="One summary line per model")
    p_print.add_argument("--sort_r2", action="store_true",
                         help="With --compact: order each N's lines by mean R2, highest first")

    p_fig1 = sub.add_parser("fig1", description=FIG1_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter,
                            help="Draw Figure 1 of the reproduction from runs/")
    p_fig1.add_argument("--output", type=Path, default=REPO_ROOT / "figures/fig1.png",
                        help="PNG path; the PDF goes next to it (default: %(default)s)")

    p_fig2 = sub.add_parser("fig2", description=FIG2_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter,
                            help="Draw Figure 2 of the reproduction (CosmoBench) from runs/")
    p_fig2.add_argument("--target", choices=list(FIG2_TARGETS), default="Omega_m",
                        help="The cosmological parameter to plot (default: %(default)s)")
    p_fig2.add_argument("--output", type=Path, default=None,
                        help="PNG path; the PDF goes next to it (default: figures/fig2.png for Omega_m, "
                             "figures/fig2_sigma8.png for sigma_8)")

    args = parser.parse_args()
    {"print": lambda a: run_print(a, p_print), "fig1": run_fig1, "fig2": run_fig2}[args.command](args)


if __name__ == "__main__":
    main()
