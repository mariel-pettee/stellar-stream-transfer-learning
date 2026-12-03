"""Makes the plots of the reproduction under figures/. For now it makes one: Figure 1 of the paper (arXiv 2611.36663), from the runs in runs/.

It uses the same code and layout as reproduce_results/reproduce_main_figure.ipynb, which draws the paper's figure from paper_runs.tar.gz, with three differences:
- The R^2 reference variance Var(y_test) comes from the true targets (pid) that the runs store with their shared-test predictions, not from a label file, because the SMHM fix changed the 10k dataset. Every run must have the same test targets.
- Each model has 3 seeds at every size (the paper has 10 at N = 24 and 60).
- All four columns are always drawn; a size without runs stays an empty column.
A model without results is left out of the figure, with a warning, so the figure fills in as runs finish.

Needs LaTeX on PATH (module load texlive/2024).

    python src/make_plots.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from build_results_table import build_table  # noqa: E402
from compute_bootstrap_shared_test import load_predictions  # noqa: E402
from exp_paths import EVAL_DATASET_SIZE, get_run_dir, get_target_stats_path  # noqa: E402

DATASET_SIZES = [40, 100, 300, 1000]
SEEDS = range(3)

# (folder name, display name): the models of the paper's figure, as in the notebook.
MODELS = [
    ("eigenvalue_regression", "eigenvalue_regression"),
    ("deepsets", "DeepSets"),
    ("deepsets_lr1e-4", "DeepSets_lr1e-4"),
    ("deepsets_lr5e-4", "DeepSets_lr5e-4"),
    ("deepsets_lr5e-3", "DeepSets_lr5e-3"),
    ("deepsets_lr1e-2", "DeepSets_lr1e-2"),
    ("omnilearned_scratch", "OmniLearned_Scratch"),
    ("omnilearned_scratch_lr1e-5", "OmniLearned_Scratch_lr1e-5"),
    ("omnilearned_scratch_lr1e-4", "OmniLearned_Scratch_lr1e-4"),
    ("omnilearned_scratch_lr5e-4", "OmniLearned_Scratch_lr5e-4"),
    ("omnilearned_scratch_lr1e-3", "OmniLearned_Scratch_lr1e-3"),
    ("omnilearned_jet_finetune", "OmniLearned_Finetune"),
    ("omnicosmos_camels_finetune", "OmniCosmos_CAMELS"),
    ("omnicosmos_quijote_finetune", "OmniCosmos_Quijote"),
    ("omnilearned_proxy_cube_finetune", "proxy_cube"),
    ("omnilearned_proxy_bounded_ball_finetune", "proxy_bounded_ball"),
    ("omnilearned_proxy_gaussian_ball_finetune", "proxy_gaussian_ball"),
    ("omnilearned_proxy_box_finetune", "proxy_box"),
    ("omnilearned_proxy_bounded_ellipsoid_finetune", "proxy_bounded_ellipsoid"),
    ("omnilearned_proxy_gaussian_ellipsoid_finetune", "proxy_gaussian_ellipsoid"),
    ("omnilearned_proxy_eigen_lambda1_finetune", "proxy_stream_eigenvalues_lambda1"),
    ("omnilearned_proxy_eigen_lambda2_finetune", "proxy_stream_eigenvalues_lambda2"),
    ("omnilearned_proxy_eigen_lambda3_finetune", "proxy_stream_eigenvalues_lambda3"),
]


def test_label_variance(model_list, seeds):
    """Computes Var(y_test), the R^2 denominator, from the true targets (pid) that the runs store with their shared-test predictions, in raw units.

    Returns the variance as a float. Raises FileNotFoundError if no run has predictions yet, and ValueError if two runs have different test targets.

    `model_list`: (target_columns, dataset_size, folder, display name) tuples, as for build_table.
    `seeds`: the run indices to look in.
    """
    reference, reference_path = None, None
    for target_columns, size, folder, _ in model_list:
        stats_path = get_target_stats_path(REPO_ROOT, target_columns, size)
        for seed in seeds:
            run_dir = get_run_dir(REPO_ROOT, target_columns, size, folder, seed)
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


def main():
    """Writes the figure, as PNG and PDF.

    Returns nothing.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, default=REPO_ROOT / "figures/fig1.png",
                   help="PNG path; the PDF goes next to it (default: %(default)s)")
    args = p.parse_args()

    model_list = [("3d_x_y_z", size, folder, name) for size in DATASET_SIZES for folder, name in MODELS]
    r2_reference_var = test_label_variance(model_list, SEEDS)
    print(f"R^2 reference Var(y_test) = {r2_reference_var:.6f}")
    build_table(
        model_list,
        repo_root=REPO_ROOT,
        epochs=100,
        indices=SEEDS,
        r2_reference_var=r2_reference_var,
        save_scatter=str(args.output),
        test_csv_name="shared_test10000/bootstrap.csv",
        error_column="Test_Loss_Bootstrap_Std",
        combine_errors=True,
        figure_sizes=DATASET_SIZES,
    )


if __name__ == "__main__":
    main()
