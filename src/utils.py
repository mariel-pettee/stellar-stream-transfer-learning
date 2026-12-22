"""Shared constants and helpers: tasks, folder and file names, split bounds, normalization statistics and stream geometry.

Every other module in src/ imports from this file. It needs only numpy and h5py.
"""
from pathlib import Path

import h5py
import numpy as np

# The repo root, the parent of src/.
REPO_ROOT = Path(__file__).resolve().parent.parent

VALID_DATASET_SIZES = (40, 100, 300, 1000, 10000)

# Regression tasks.
# dir_prefix goes in front of the experiment folder name (<dir_prefix><target_columns>_<size>), raw_prefix names data/raw/streams/<raw_prefix>_<size>.h5, and label_key names the target in printed tables.
# scripts/common.sh mirrors the first two.
TASKS = {
    "prog_mass": {"dir_prefix": "prog_mass_", "raw_prefix": "prog_mass_reg_dataset", "label_key": "Log_Prog_Mass"},
    "subhalo":   {"dir_prefix": "subhalo_",   "raw_prefix": "subhalo_reg_dataset",   "label_key": "Log_Pert_M10pc"},
}
DEFAULT_TASK = "prog_mass"

# Pretraining datasets (the synthetic proxies and the stream-eigenvalue proxy) belong to no downstream task, so their folders never get a task prefix.
PRETRAIN_COLUMN_PREFIXES = ("3d_proxy_", "3d_x_y_z_eigenvalues")

# Processed data and runs live in two separate trees under the repo root, each with one folder per dataset_key:
# data/processed/<group>/<dataset_key>/ (written by the data-preparation scripts) and runs/<dataset_key>/<model>/run_<idx>/.
# <group> is "streams" for a real-stream dataset and "shapes" for a pretraining dataset (see processed_group).
PROCESSED_DIR = Path("data") / "processed"
PROCESSED_STREAMS_GROUP = "streams"
PROCESSED_SHAPES_GROUP = "shapes"
RUNS_DIR = "runs"

# Every downstream model is also scored on one shared test set, the test split of this dataset size.
# Each run keeps everything from that evaluation in run_<idx>/shared_test<N>/: the predictions (outputs__streams_0.npz for OmniLearned, predictions.npz otherwise), loss_history.csv and bootstrap.csv.
# OmniLearned reads that test split from its own size's data/processed/streams/<dataset_key>/shared_test<N>/.
EVAL_DATASET_SIZE = 10000
SHARED_TEST_CSV = "loss_history.csv"
BOOTSTRAP_CSV = "bootstrap.csv"

INPUT_STATS_NPZ = "input_stats.npz"
TARGET_STATS_NPZ = "target_stats.npz"

# Every dataset is split 3:1:1 in stream order: train is [0, int(n*TRAIN_FRAC)), val is up to int(n*VAL_FRAC), test is the rest.
TRAIN_FRAC = 0.6
VAL_FRAC = 0.8


def split_bounds(n):
    """Gives the split bounds of a dataset of n streams.

    Returns (train_end, val_end): train is [0, train_end), val is [train_end, val_end), test is [val_end, n).

    `n`: the number of streams.
    """
    return int(n * TRAIN_FRAC), int(n * VAL_FRAC)


def validate_dataset_size(dataset_size):
    """Checks that a dataset size is one of VALID_DATASET_SIZES.

    Returns the size as an int; raises ValueError otherwise.

    `dataset_size`: the size, as an int or a string.
    """
    size = int(dataset_size)
    if size not in VALID_DATASET_SIZES:
        raise ValueError(
            f"Unsupported dataset_size={size}. Expected one of {VALID_DATASET_SIZES}."
        )
    return size


def dataset_key(target_columns, dataset_size, task=DEFAULT_TASK):
    """Builds the experiment folder name of a dataset.

    Returns e.g. 'prog_mass_3d_x_y_z_1000', or '3d_proxy_cube_10000' for a pretraining dataset, which has no task prefix.

    `target_columns`: the input columns, e.g. '3d_x_y_z', or a pretraining dataset's name, e.g. '3d_proxy_cube'.
    `dataset_size`: the total number of streams (train+val+test).
    `task`: 'prog_mass' or 'subhalo', the folder prefix.
    """
    size = validate_dataset_size(dataset_size)
    prefix = "" if target_columns.startswith(PRETRAIN_COLUMN_PREFIXES) else TASKS[task]["dir_prefix"]
    return f"{prefix}{target_columns}_{size}"


def processed_group(key):
    """Gives the data/processed/ subfolder that holds a dataset: "shapes" for a pretraining dataset, else "streams".

    `key`: a dataset_key, e.g. 'prog_mass_3d_x_y_z_40' or '3d_proxy_cube_10000'.
    """
    return PROCESSED_SHAPES_GROUP if key.startswith(PRETRAIN_COLUMN_PREFIXES) else PROCESSED_STREAMS_GROUP


def get_processed_dir(repo_root, target_columns, dataset_size, task=DEFAULT_TASK):
    """Gives a dataset's processed-data folder, <repo_root>/data/processed/<group>/<dataset_key>/ (group as in processed_group).

    It holds streams/ (the OmniLearned splits and stats), and for a downstream dataset also shared_test<N>/.

    Returns a Path.

    `repo_root`: the repo root.
    `target_columns`, `dataset_size`, `task`: as in dataset_key.
    """
    key = dataset_key(target_columns, dataset_size, task)
    return Path(repo_root) / PROCESSED_DIR / processed_group(key) / key


def get_dataset_dir(repo_root, target_columns, dataset_size, task=DEFAULT_TASK):
    """Gives a dataset's runs folder, <repo_root>/runs/<dataset_key>/, which holds one folder per model.

    Returns a Path.

    `repo_root`: the repo root.
    `target_columns`, `dataset_size`, `task`: as in dataset_key.
    """
    return Path(repo_root) / RUNS_DIR / dataset_key(target_columns, dataset_size, task)


def get_model_dir(repo_root, target_columns, dataset_size, target_model, task=DEFAULT_TASK):
    """Gives a model's folder, <dataset dir>/<target_model>/.

    Returns a Path.

    `repo_root`, `target_columns`, `dataset_size`, `task`: as in get_dataset_dir.
    `target_model`: the model folder name, e.g. 'omnilearned_scratch'.
    """
    return get_dataset_dir(repo_root, target_columns, dataset_size, task) / target_model


def get_target_stats_path(repo_root, target_columns, dataset_size, task=DEFAULT_TASK):
    """Gives the path of a dataset's target_stats.npz, the train split's target mean and std.

    Returns <processed dir>/streams/target_stats.npz as a Path.

    `repo_root`, `target_columns`, `dataset_size`, `task`: as in get_processed_dir.
    """
    return get_processed_dir(repo_root, target_columns, dataset_size, task) / "streams" / TARGET_STATS_NPZ


def load_target_stats(path):
    """Loads the train split's target mean and std, as data.py prepare saved them.

    Returns (mean, std) as floats.

    `path`: a target_stats.npz.
    """
    stats = np.load(path)
    return float(stats["mean"]), float(stats["std"])


def compute_input_stats(train_inputs):
    """Computes the input normalization statistics of a train split.

    Returns (mean, std) arrays with one entry per axis, applied as (x - mean) / std: the mean is each axis's mean over every particle of every cloud, and every std is the same number, the std of all x, y and z values pooled after each axis is centred, i.e. the square root of the average of the three axis variances.

    Padding rows (all three coordinates zero, see padding_mask) are left out. The streams and the geometric
    shapes have none; the CosmoBench pretraining datasets have clouds of variable size, zero-padded.

    `train_inputs`: the train split, of shape (n_clouds, n_particles, 3) holding x, y, z.
    """
    if train_inputs.shape[-1] != 3:
        raise ValueError(f"Expected x, y, z inputs, got {train_inputs.shape[-1]} features")
    pad = padding_mask(train_inputs)
    points = train_inputs[~pad] if pad.any() else train_inputs.reshape(-1, 3)
    mean = points.mean(axis=0, dtype=np.float64)
    scale = np.sqrt(points.var(axis=0, dtype=np.float64).mean())
    return mean, np.full(3, scale)


def padding_mask(inputs):
    """Marks the padding rows of zero-padded point clouds: the rows whose x, y and z are all zero.

    Returns a bool array of shape inputs.shape[:-1]. OmniLearned treats a point as padding when its z is 0, so
    padding rows must stay exactly zero after normalization.

    `inputs`: point clouds, of shape (..., 3).
    """
    return (inputs == 0).all(axis=-1)


def load_input_stats(path):
    """Loads the train split's input mean and std, as data.py prepare saved them.

    Returns (mean, std) arrays with one entry per input feature.

    `path`: an input_stats.npz.
    """
    stats = np.load(path)
    return stats["mean"], stats["std"]


def get_processed_dir_of_run(run_dir):
    """Gives the processed-data folder that a run folder trains on, from the run folder's own path.

    Returns <repo_root>/data/processed/<group>/<dataset_key>/ as a Path, for run_dir = <repo_root>/runs/<dataset_key>/<model>/run_<idx>.

    `run_dir`: a run folder.
    """
    run_dir = Path(run_dir).resolve()
    key = run_dir.parents[1].name
    return run_dir.parents[3] / PROCESSED_DIR / processed_group(key) / key


def get_run_dir(repo_root, target_columns, dataset_size, target_model, run_idx, task=DEFAULT_TASK):
    """Gives one run's folder, <model dir>/run_<run_idx>/.

    Returns a Path.

    `repo_root`, `target_columns`, `dataset_size`, `target_model`, `task`: as in get_model_dir.
    `run_idx`: the run index (seed).
    """
    return get_model_dir(repo_root, target_columns, dataset_size, target_model, task) / f"run_{run_idx}"


def get_results_dir(repo_root, target_columns, dataset_size, target_model, run_idx, task=DEFAULT_TASK):
    """Gives a run's results folder, <run dir>/results/.

    Returns a Path.

    `repo_root`, `target_columns`, `dataset_size`, `target_model`, `run_idx`, `task`: as in get_run_dir.
    """
    return get_run_dir(repo_root, target_columns, dataset_size, target_model, run_idx, task) / "results"


def get_loss_history_csv_path(repo_root, target_columns, dataset_size, target_model, run_idx, filename="loss_history.csv", task=DEFAULT_TASK):
    """Gives the path of a run's CSV in its results folder.

    Returns <run dir>/results/<filename> as a Path.

    `repo_root`, `target_columns`, `dataset_size`, `target_model`, `run_idx`, `task`: as in get_run_dir.
    `filename`: the CSV name, loss_history.csv by default.
    """
    return get_results_dir(repo_root, target_columns, dataset_size, target_model, run_idx, task) / filename


def shared_test_dirname(eval_dataset_size=EVAL_DATASET_SIZE):
    """Gives the name of a run's shared-test folder.

    Returns e.g. 'shared_test10000'.

    `eval_dataset_size`: the size whose test split is the shared test set (10000 by default).
    """
    return f"shared_test{eval_dataset_size}"


def get_shared_test_dir(repo_root, target_columns, dataset_size, target_model, run_idx, eval_dataset_size=EVAL_DATASET_SIZE, task=DEFAULT_TASK):
    """Gives a run's shared-test folder, <run dir>/shared_test<N>/.

    Returns a Path.

    `repo_root`, `target_columns`, `dataset_size`, `target_model`, `run_idx`, `task`: as in get_run_dir.
    `eval_dataset_size`: as in shared_test_dirname.
    """
    return get_run_dir(repo_root, target_columns, dataset_size, target_model, run_idx, task) / shared_test_dirname(eval_dataset_size)


# ---------------------------------------------------------------------------
# Processed split files (written by data.py prepare, read by DeepSets and the baselines)
# A downstream dataset folder, data/processed/streams/<task>_<target_columns>_<size>/, holds
# streams/<split>/<split>_streams.hdf5 for train, val and test, and shared_test<N>/streams/test/test_streams.hdf5.
# Each file has 'data' (the inputs, normalized with the train split's input stats), 'pid' (the target,
# z-scored with the train split's target stats) and 'original_idx' (each stream's row in the raw file).
# ---------------------------------------------------------------------------

def split_file(data_dir, split):
    """Gives the path of one split of a dataset.

    Returns <data_dir>/streams/<split>/<split>_streams.hdf5 as a Path.

    `data_dir`: a dataset folder, data/processed/streams/<dataset>/.
    `split`: 'train', 'val' or 'test'.
    """
    return Path(data_dir) / "streams" / split / f"{split}_streams.hdf5"


def shared_test_file(data_dir, eval_dataset_size=EVAL_DATASET_SIZE):
    """Gives the path of a dataset's copy of the shared test set, normalized with this dataset's train stats.

    Returns <data_dir>/shared_test<N>/streams/test/test_streams.hdf5 as a Path.

    `data_dir`: a dataset folder, data/processed/streams/<dataset>/.
    `eval_dataset_size`: the size whose test split is the shared test set.
    """
    return Path(data_dir) / shared_test_dirname(eval_dataset_size) / "streams" / "test" / "test_streams.hdf5"


def target_stats(data_dir):
    """Loads the train split's target mean and std, with which every split's target is z-scored.

    Returns (mean, std) as floats. Raises ValueError for data in the old format, which z-scored only the train and val targets (no 'all_splits' key).

    `data_dir`: a dataset folder, data/processed/streams/<dataset>/.
    """
    path = Path(data_dir) / "streams" / TARGET_STATS_NPZ
    if "all_splits" not in np.load(path).files:
        raise ValueError(f"{path} has no all_splits key: old-format data with a raw test target; "
                         "regenerate it with scripts/preprocess_data.sh streams")
    return load_target_stats(path)


def load_targets(h5_path):
    """Loads the z-scored target of every stream in one split file.

    Returns a 1-D float64 array.

    `h5_path`: a split file, as from split_file or shared_test_file.
    """
    with h5py.File(h5_path, 'r') as f:
        return f['pid'][:].reshape(-1)


# ---------------------------------------------------------------------------
# Geometry: random rotations and PCA of point clouds
# ---------------------------------------------------------------------------

def random_rotation(rng):
    """Draws a random 3D rotation: Rz @ Ry @ Rx, with the three angles uniform in [0, 2*pi).

    Returns the 3x3 rotation matrix.

    `rng`: a numpy Generator.
    """
    theta = rng.uniform(0, 2 * np.pi, 3)
    rx = np.array([[1, 0, 0],
                   [0, np.cos(theta[0]), -np.sin(theta[0])],
                   [0, np.sin(theta[0]), np.cos(theta[0])]])
    ry = np.array([[np.cos(theta[1]), 0, np.sin(theta[1])],
                   [0, 1, 0],
                   [-np.sin(theta[1]), 0, np.cos(theta[1])]])
    rz = np.array([[np.cos(theta[2]), -np.sin(theta[2]), 0],
                   [np.sin(theta[2]), np.cos(theta[2]), 0],
                   [0, 0, 1]])
    return rz @ ry @ rx


def pca_axes(points):
    """Runs a PCA of one point cloud.

    Returns (sigmas, eigvecs, center): the square roots of the covariance eigenvalues sorted descending, the matching eigenvectors as columns, and the centroid.

    `points`: an (n, 3) array.
    """
    center = points.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(np.cov((points - center).T))
    order = np.argsort(eigvals)[::-1]
    return np.sqrt(np.maximum(eigvals[order], 0)), eigvecs[:, order], center


def sqrt_eigenvalues(points, progress=False):
    """Computes each stream's PCA spatial scales, the square roots of its covariance eigenvalues.

    Returns an (n_streams, 3) array, largest first, in the units of `points` (kpc for raw streams).

    `points`: an (n_streams, n_points, >=3) array (or h5py dataset) with x, y, z first.
    `progress`: print a progress line every 1000 streams.
    """
    out = np.zeros((points.shape[0], 3))
    for i in range(points.shape[0]):
        if progress and i % 1000 == 0:
            print(f"  Extracting eigenvalues {i}/{points.shape[0]}...", flush=True)
        pts = points[i, :, 0:3]
        eigvals = np.linalg.eigvalsh(np.cov((pts - pts.mean(axis=0)).T))
        out[i] = np.sqrt(np.maximum(eigvals[np.argsort(eigvals)[::-1]], 0))
    return out
