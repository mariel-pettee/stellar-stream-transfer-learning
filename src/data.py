"""Makes the training data: the raw synthetic proxies, the processed split files, and the stream-eigenvalue proxy.

Subcommands:
    prepare       processes one dataset, the real streams or a synthetic proxy, into the split files that OmniLearned and DeepSets both read.
                  With --generate_proxy it draws a raw synthetic proxy instead, which a later `prepare` run processes like a raw stream file.
    eigen-proxy   builds the 3d_x_y_z_eigenvalues_lambda{K} proxy from the prog_mass N=10000 processed streams.
    r2-labels     extracts the raw test-split targets of a raw dataset, for the R^2 reference variance.

The data is split 3:1:1 into train/val/test in stream order (utils.split_bounds), with inputs normalized and targets z-scored with train-split statistics, in every split.
scripts/preprocess_data.sh runs `prepare` and `eigen-proxy`; scripts/generate_data.sh shapes runs `prepare --generate_proxy`.
"""
import argparse
import datetime
import time
import zlib
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

from utils import (DEFAULT_TASK, EVAL_DATASET_SIZE, INPUT_STATS_NPZ, REPO_ROOT, TARGET_STATS_NPZ, TASKS,
                   VALID_DATASET_SIZES, compute_input_stats, dataset_key, get_processed_dir, load_input_stats, load_target_stats,
                   random_rotation, shared_test_dirname, split_bounds, sqrt_eigenvalues)

# The --target_columns of the real streams (the downstream tasks, not the proxies), whose inputs are the x, y, z columns of the raw Cartesian_data.
REAL_STREAM_COLUMNS = ('3d_x_y_z',)
XYZ_COLUMNS = [0, 1, 2]
SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Synthetic proxy shapes
# ---------------------------------------------------------------------------
# Each sample_* function draws the unrotated (n, 3) points of one shape with given parameters.
# Each _draw_* function draws one point cloud of a synthetic proxy: first the parameters, then the points (sample_*), then the rotation, if any.
# Each _draw_* function returns (targets, points): the shape's parameters, and the (n, 3) point cloud.

def sample_cube(a, n, rng):
    """Draws n points uniform inside a cube of edge a, centred on the origin.

    Returns an (n, 3) array.

    `a`: the edge length.
    `n`: the number of points.
    `rng`: a numpy Generator.
    """
    return rng.uniform(-a / 2.0, a / 2.0, size=(n, 3))


def sample_bounded_ball(r, n, rng):
    """Draws n points uniform inside a ball of radius r: directions from normalized Gaussians, radii r * U^(1/3).

    Returns an (n, 3) array.

    `r`: the radius.
    `n`: the number of points.
    `rng`: a numpy Generator.
    """
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = r * rng.uniform(0.0, 1.0, size=n) ** (1.0 / 3.0)
    return dirs * radii[:, None]


def sample_gaussian_ball(sigma, n, rng):
    """Draws n points of an isotropic Gaussian with the same sigma on all three axes.

    Returns an (n, 3) array.

    `sigma`: the standard deviation per axis.
    `n`: the number of points.
    `rng`: a numpy Generator.
    """
    return rng.normal(0.0, sigma, size=(n, 3))


def sample_box(semi_edges, n, rng):
    """Draws n points uniform inside an axis-aligned box of semi-edges (a, b, c).

    Returns an (n, 3) array.

    `semi_edges`: (a, b, c), the half edge lengths along x, y and z.
    `n`: the number of points.
    `rng`: a numpy Generator.
    """
    a, b, c = semi_edges
    return np.stack([
        rng.uniform(-a, a, n),
        rng.uniform(-b, b, n),
        rng.uniform(-c, c, n),
    ], axis=1)


def sample_bounded_ellipsoid(semi_axes, n, rng):
    """Draws n points uniform inside an axis-aligned ellipsoid of semi-axes (a, b, c).

    Points are uniform in the unit ball, then scaled per axis, which keeps them uniform because a diagonal scaling has a constant Jacobian.

    Returns an (n, 3) array.

    `semi_axes`: (a, b, c), the semi-axes along x, y and z.
    `n`: the number of points.
    `rng`: a numpy Generator.
    """
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = rng.uniform(0.0, 1.0, size=n) ** (1.0 / 3.0)
    return dirs * radii[:, None] * np.array(semi_axes)


def sample_gaussian_ellipsoid(sigmas, n, rng):
    """Draws n points of an axis-aligned Gaussian with standard deviations (sigma_x, sigma_y, sigma_z).

    Returns an (n, 3) array.

    `sigmas`: (sigma_x, sigma_y, sigma_z).
    `n`: the number of points.
    `rng`: a numpy Generator.
    """
    sigma_x, sigma_y, sigma_z = sigmas
    x = rng.normal(0, sigma_x, n)
    y = rng.normal(0, sigma_y, n)
    z = rng.normal(0, sigma_z, n)
    return np.vstack((x, y, z)).T


def _draw_cube(rng, n):
    """A cube of edge a, uniform inside, randomly rotated; target a."""
    a = rng.uniform(0.5, 50.0)
    points = sample_cube(a, n, rng)
    return [a], points @ random_rotation(rng).T


def _draw_bounded_ball(rng, n):
    """A ball of radius r, uniform inside; target r."""
    r = rng.uniform(0.5, 30.0)
    return [r], sample_bounded_ball(r, n, rng)


def _draw_gaussian_ball(rng, n):
    """An isotropic Gaussian with the same sigma on all three axes; target sigma."""
    sigma = rng.uniform(0.5, 30.0)
    return [sigma], sample_gaussian_ball(sigma, n, rng)


def _draw_box(rng, n):
    """A box of semi-edges a > b > c, uniform inside, randomly rotated; targets a, b, c.

    Its ranges are bounded_ellipsoid's, so box vs bounded_ellipsoid is a clean cornered-vs-smooth ablation with the same maximum extent per axis.
    """
    a = rng.uniform(10.0, 30.0)
    b = rng.uniform(1.0, 5.0)
    c = rng.uniform(0.1, 2.0)
    points = sample_box([a, b, c], n, rng)
    return [a, b, c], points @ random_rotation(rng).T


def _draw_bounded_ellipsoid(rng, n):
    """An ellipsoid of semi-axes a > b > c, uniform inside, randomly rotated; targets a, b, c.

    Its ranges are gaussian_ellipsoid's, so the two are a clean hard-vs-soft ablation.
    """
    a = rng.uniform(10.0, 30.0)
    b = rng.uniform(1.0, 5.0)
    c = rng.uniform(0.1, 2.0)
    points = sample_bounded_ellipsoid([a, b, c], n, rng)
    return [a, b, c], points @ random_rotation(rng).T


def _draw_gaussian_ellipsoid(rng, n):
    """A Gaussian with sigma_x > sigma_y > sigma_z, randomly rotated; targets sigma_x, sigma_y, sigma_z."""
    sigma_x = rng.uniform(10.0, 30.0)
    sigma_y = rng.uniform(1.0, 5.0)
    sigma_z = rng.uniform(0.1, 2.0)
    points = sample_gaussian_ellipsoid([sigma_x, sigma_y, sigma_z], n, rng)
    return [sigma_x, sigma_y, sigma_z], points @ random_rotation(rng).T


# The raw synthetic proxies: name -> (seed tag, target names, draw function).
# The seed tag seeds the proxy's generator (see generate_raw_proxy). The two ellipsoids keep the
# tags of their earlier names (3d_proxy_hard_ellipsoid, 3d_proxy_ellipsoid), so they still draw
# the same numbers.
PROXY_SHAPES = {
    "3d_proxy_cube":               ("3d_proxy_cube",           ["a"], _draw_cube),
    "3d_proxy_bounded_ball":       ("3d_proxy_bounded_ball",   ["r"], _draw_bounded_ball),
    "3d_proxy_gaussian_ball":      ("3d_proxy_gaussian_ball",  ["sigma"], _draw_gaussian_ball),
    "3d_proxy_box":                ("3d_proxy_box",            ["a", "b", "c"], _draw_box),
    "3d_proxy_bounded_ellipsoid":  ("3d_proxy_hard_ellipsoid", ["a", "b", "c"], _draw_bounded_ellipsoid),
    "3d_proxy_gaussian_ellipsoid": ("3d_proxy_ellipsoid",      ["sigma_x", "sigma_y", "sigma_z"], _draw_gaussian_ellipsoid),
}

# The column of a proxy's targets that pretraining uses; None keeps the only one.
# The anisotropic shapes keep column 0, their longest axis, so every proxy has one target.
PROXY_TARGET_COLUMN = {
    "3d_proxy_cube":               None,
    "3d_proxy_bounded_ball":       None,
    "3d_proxy_gaussian_ball":      None,
    "3d_proxy_box":                0,
    "3d_proxy_bounded_ellipsoid":  0,
    "3d_proxy_gaussian_ellipsoid": 0,
}


def generate_raw_proxy(name, num_shapes, num_particles, output, seed=0):
    """Draws a synthetic proxy's point clouds and targets, in raw units, in the layout of the raw stream files.

    Returns nothing; writes `output` with Cartesian_data (num_shapes, num_particles, 3) and pid (num_shapes, n_targets), both float32, and the target names as pid's 'columns' attribute.

    The proxy's generator is seeded with `seed` and the crc32 of its seed tag, so a rerun reproduces the file and no two proxies share random numbers.

    `name`: a key of PROXY_SHAPES.
    `num_shapes`: the number of point clouds.
    `num_particles`: the points per cloud (4,000, as in the real streams).
    `output`: the HDF5 path.
    `seed`: the base seed.
    """
    seed_tag, target_names, draw = PROXY_SHAPES[name]
    rng = np.random.default_rng([seed, zlib.crc32(seed_tag.encode())])
    data = np.zeros((num_shapes, num_particles, 3), dtype=np.float32)
    targets = np.zeros((num_shapes, len(target_names)), dtype=np.float32)
    for i in tqdm(range(num_shapes), desc=f"Generating {name}"):
        targets[i], data[i] = draw(rng, num_particles)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    with h5py.File(tmp, 'w') as f:
        f.create_dataset('Cartesian_data', data=data)
        ds = f.create_dataset('pid', data=targets)
        ds.attrs['columns'] = target_names
        f.attrs['seed'] = seed
        f.attrs['seed_tag'] = seed_tag
    tmp.replace(output)
    print(f"Created {output}: Cartesian_data {data.shape}, pid {targets.shape} ({', '.join(target_names)})")


# ---------------------------------------------------------------------------
# prepare: raw HDF5 -> split files
# ---------------------------------------------------------------------------

def validate_input_raw_size(input_raw, dataset_size):
    """Checks that the raw HDF5 holds dataset_size streams.

    Returns nothing; raises KeyError if the file has no 'pid' dataset and ValueError if its stream count differs.

    `input_raw`: the raw HDF5 path.
    `dataset_size`: the expected number of streams.
    """
    with h5py.File(input_raw, 'r') as f:
        if 'pid' not in f:
            raise KeyError(f"Dataset 'pid' not found in input file: {input_raw}")
        actual_size = int(f['pid'].shape[0])

    if actual_size != dataset_size:
        raise ValueError(
            f"Input raw size mismatch: expected dataset_size={dataset_size}, "
            f"but found {actual_size} samples in {input_raw}."
        )


def _require_train_stats(stats_file):
    """Checks that the train split saved its stats file.

    Returns nothing; raises FileNotFoundError if the train split was not processed first.

    `stats_file`: the stats file's path.
    """
    if not stats_file.exists():
        raise FileNotFoundError(f"Cannot find {stats_file}. Please process 'train' split first!")


def standardize_target(y, split, output_dir):
    """z-scores a real-stream target with the train split's mean and population std, which the train split saves to streams/target_stats.npz.

    Returns the z-scored target.

    `y`: the split's targets.
    `split`: 'train', 'val' or 'test'; val and test need the train split processed first (FileNotFoundError otherwise).
    `output_dir`: the data folder, holding streams/.
    """
    stats_file = Path(output_dir) / "streams" / TARGET_STATS_NPZ
    if split == 'train':
        mean, std = float(np.mean(y)), float(np.std(y))
        np.savez(stats_file, mean=mean, std=std, all_splits=True)
        print(f"Train target - Mean: {mean:.6f}, Std: {std:.6f} (saved to {stats_file})")
    else:
        _require_train_stats(stats_file)
        mean, std = load_target_stats(stats_file)
    return (y - mean) / std


def standardize_input(x, split, output_dir):
    """Normalizes an x, y, z input array with the train split's statistics (utils.compute_input_stats), which the train split saves to streams/input_stats.npz.

    Returns the normalized array, in x's dtype.

    `x`: the split's inputs, shape (n_clouds, n_particles, 3).
    `split`: 'train', 'val' or 'test'; val and test need the train split processed first (FileNotFoundError otherwise).
    `output_dir`: the data folder, holding streams/.
    """
    stats_file = Path(output_dir) / "streams" / INPUT_STATS_NPZ
    if split == 'train':
        mean, std = compute_input_stats(x)
        np.savez(stats_file, mean=mean, std=std)
        print(f"Train inputs - Mean: {np.round(mean, 4)}, Std: {np.round(std, 4)} (saved to {stats_file})")
    else:
        _require_train_stats(stats_file)
        mean, std = load_input_stats(stats_file)
    return ((x - mean) / std).astype(x.dtype)


def standardize_proxy_target(y, column, split, stats_file):
    """z-scores a proxy's targets with the train split's mean and population std, in every split, then keeps one column.

    Returns the z-scored target, of shape (n, 1) if `column` is set, else y's shape.

    `y`: the split's targets, shape (n, n_targets).
    `column`: the target column to keep, or None to keep all.
    `split`: 'train', 'val' or 'test'; val and test need the train split processed first (FileNotFoundError otherwise).
    `stats_file`: where the train split saves the mean and std of the kept column(s).
    """
    if split == 'train':
        mean, std = y.mean(axis=0), y.std(axis=0)
        if column is not None:
            mean, std = mean[column:column + 1], std[column:column + 1]
        np.savez(stats_file, mean=mean, std=std)
        print(f"Train target - Mean: {np.round(mean, 4)}, Std: {np.round(std, 4)} (saved to {stats_file})")
    else:
        _require_train_stats(stats_file)
        stats = np.load(stats_file)
        mean, std = stats['mean'], stats['std']
    if column is not None:
        y = y[:, column:column + 1]
    return (y - mean) / std


def _write_split(p, name, data, pid, start, end):
    """Writes one split file and its file_index.npy.

    Returns nothing; writes <p>/<name>_streams.hdf5 (data, pid, original_idx = start..end-1) and <p>/file_index.npy.

    `p`: the split's folder, which must exist.
    `name`: the split name, which names the file.
    `data`, `pid`: the normalized inputs and z-scored targets.
    `start`, `end`: the split's row range in the raw file.
    """
    with h5py.File(p / f"{name}_streams.hdf5", 'w') as out_f:
        out_f.create_dataset('data', data=data, compression="gzip")
        out_f.create_dataset('pid', data=pid, compression="gzip")
        out_f.create_dataset('original_idx', data=np.arange(start, end))
    np.save(p / "file_index", np.vstack((np.zeros(end - start, dtype=int), np.arange(end - start, dtype=int))).T)


def write_shared_test(eval_raw, output_dir):
    """Writes the size-EVAL_DATASET_SIZE dataset's test split as the shared-test copy this dataset's models are scored on.

    Returns nothing; writes test_streams.hdf5 and file_index.npy to <output_dir>/shared_test<N>/streams/test/, and raises ValueError if eval_raw does not hold EVAL_DATASET_SIZE streams.

    The split boundary is utils.split_bounds, as in process_omnilearned.

    `eval_raw`: the raw HDF5 of the size-EVAL_DATASET_SIZE dataset.
    `output_dir`: this dataset's data folder, whose streams/input_stats.npz and streams/target_stats.npz must already exist.
    """
    with h5py.File(eval_raw, 'r') as f:
        n_streams = int(f['pid'].shape[0])
        if n_streams != EVAL_DATASET_SIZE:
            raise ValueError(f"--shared_test_raw has {n_streams} streams, expected {EVAL_DATASET_SIZE}: {eval_raw}")
        start = split_bounds(n_streams)[1]
        data = f['Cartesian_data'][start:, :, XYZ_COLUMNS]
        pid = f['pid'][start:]

    mean, std = load_input_stats(Path(output_dir) / "streams" / INPUT_STATS_NPZ)
    data = ((data - mean) / std).astype(data.dtype)
    pid = standardize_target(pid, 'test', output_dir)

    p = Path(output_dir) / shared_test_dirname() / "streams" / "test"
    p.mkdir(parents=True, exist_ok=True)
    _write_split(p, "test", data, pid, start, n_streams)
    print(f"Created {p / 'test_streams.hdf5'}: shared test split, indices {start} to {n_streams - 1}")


def process_omnilearned(input_raw, output_dir, target_columns):
    """Writes OmniLearned's train/val/test splits (3:1:1, in stream order) of the real streams or of a proxy.

    Returns nothing; writes, for each split, <output_dir>/streams/<split>/<split>_streams.hdf5 (data, pid, original_idx) and file_index.npy, plus the stats files.

    `input_raw`: the raw HDF5 path: a raw stream file, or a raw proxy file from generate_raw_proxy.
    `output_dir`: the data folder.
    `target_columns`: '3d_x_y_z' for the real streams, or a key of PROXY_SHAPES.
    """
    column = None if target_columns in REAL_STREAM_COLUMNS else PROXY_TARGET_COLUMN[target_columns]
    proxy_stats_file = Path(output_dir) / "streams" / f"{target_columns.removeprefix('3d_proxy_')}_stats.npz"

    with h5py.File(input_raw, 'r') as f:
        cart_ds = f['Cartesian_data']
        pid_reg_ds = f['pid']

        num_streams = cart_ds.shape[0]
        train_split, val_split = split_bounds(num_streams)
        ranges = [
            ('train', 0, train_split),
            ('val', train_split, val_split),
            ('test', val_split, num_streams)
        ]

        for name, start, end in ranges:
            p = Path(output_dir) / "streams" / name
            p.mkdir(parents=True, exist_ok=True)

            sub_data = cart_ds[start:end, :, XYZ_COLUMNS]
            sub_pid_reg = pid_reg_ds[start:end]
            if target_columns in REAL_STREAM_COLUMNS:
                sub_pid_reg = standardize_target(sub_pid_reg, name, output_dir)
            else:
                sub_pid_reg = standardize_proxy_target(sub_pid_reg, column, name, proxy_stats_file)
            sub_data = standardize_input(sub_data, name, output_dir)
            _write_split(p, name, sub_data, sub_pid_reg, start, end)
            print(f"Created {p / f'{name}_streams.hdf5'}: pid shape {sub_pid_reg.shape}, indices {start} to {end-1}")
            print(f"Created {p / 'file_index.npy'}: file_index_array shape {(end - start, 2)}")


def run_prepare(args):
    """Runs the `prepare` subcommand: draws a raw proxy (--generate_proxy), or processes --input_raw into --output_dir.

    Returns nothing.

    `args`: the parsed `prepare` command line.
    """
    if args.generate_proxy:
        generate_raw_proxy(args.generate_proxy, args.dataset_size, args.num_particles, args.output_raw, args.seed)
        return

    start_time = time.time()
    start_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[*] Processing started at: {start_timestamp}")
    validate_input_raw_size(args.input_raw, args.dataset_size)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[*] Output directory: {output_dir}")

    process_omnilearned(args.input_raw, output_dir, args.target_columns)
    if args.shared_test_raw and args.target_columns in REAL_STREAM_COLUMNS:
        write_shared_test(args.shared_test_raw, output_dir)

    total_duration = time.time() - start_time
    formatted_time = str(datetime.timedelta(seconds=int(total_duration)))

    print("-" * 50)
    print(
        f"Data preparation "
        f"of {dataset_key(args.target_columns, args.dataset_size, args.task)} finished!"
    )
    print(f"Total time elapsed: {formatted_time} (Total {total_duration:.2f} seconds)")
    print("-" * 50)


# ---------------------------------------------------------------------------
# eigen-proxy: the stream-eigenvalue proxy, 3d_x_y_z_eigenvalues_lambda{K}
# ---------------------------------------------------------------------------

EIGEN_PROXY_DOC = """Builds the 3d_x_y_z_eigenvalues_lambda{K} proxy (K = 1, 2 or 3) directly from the shared real-stream data.

The input point clouds are exactly the 10000-size finetune data (data/processed/streams/prog_mass_3d_x_y_z_10000/streams), the same streams in the same train/val/test split; only the target changes.
Those inputs are already normalized with that train split's input stats, which are this proxy's own train stats too, so they are copied as is, together with input_stats.npz.
The target is the K-th largest PCA spatial scale, sqrt(lambda_K), in kpc, computed from the raw coordinates in --input_raw rather than from the normalized inputs (np.cov, eigvalsh, sorted descending, sqrt).
It is z-scored with train-split statistics.
lambda1 ~ stream length, lambda2 / lambda3 ~ width / thickness.

    python src/data.py eigen-proxy --index 2
"""
# The prog_mass N=10000 processed streams, whose splits and inputs the proxy reuses, and the raw file they were made from.
EIGEN_SRC_ROOT = get_processed_dir(REPO_ROOT, "3d_x_y_z", 10000, "prog_mass") / "streams"
EIGEN_RAW_H5 = REPO_ROOT / "data/raw/streams/prog_mass_reg_dataset_10000.h5"


def eigen_proxy_scales(input_raw, src_root=EIGEN_SRC_ROOT):
    """Computes the PCA spatial scales of every stream in each split of the source data.

    Returns {split: (n_streams, 3) array}, the square roots of the covariance eigenvalues, largest first, in kpc.

    `input_raw`: the raw HDF5 that the source data was made from.
    `src_root`: the source data's streams/ folder; each split's original_idx gives its rows in input_raw.
    """
    scales = {}
    with h5py.File(input_raw, "r") as raw:
        for split in SPLITS:
            with h5py.File(src_root / split / f"{split}_streams.hdf5", "r") as f:
                idx = f["original_idx"][:]
            # Each split is one contiguous block of the raw streams.
            assert np.array_equal(idx, np.arange(idx[0], idx[-1] + 1)), f"{split}: original_idx is not contiguous"
            scales[split] = sqrt_eigenvalues(raw["Cartesian_data"][idx[0]:idx[-1] + 1, :, [0, 1, 2]])
            print(f"  {split}: {scales[split].shape[0]} streams")
    return scales


def run_eigen_proxy(args):
    """Runs the `eigen-proxy` subcommand: writes the proxy dataset for --index K under --out_root, i.e. the three splits, the target stats and input_stats.npz; refuses to overwrite an existing one.

    Returns nothing.

    `args`: the parsed `eigen-proxy` command line.
    """
    k = args.index
    dst_root = get_processed_dir(args.out_root, f"3d_x_y_z_eigenvalues_lambda{k}", 10000) / "streams"
    if dst_root.exists():
        raise SystemExit(f"{dst_root} already exists -- refusing to overwrite it.")

    scales = eigen_proxy_scales(args.input_raw)
    mean = scales["train"].mean(axis=0)[k - 1]
    std = scales["train"].std(axis=0)[k - 1]

    for split in SPLITS:
        src_dir, dst_dir = EIGEN_SRC_ROOT / split, dst_root / split
        dst_dir.mkdir(parents=True)
        with h5py.File(src_dir / f"{split}_streams.hdf5", "r") as f_in, \
                h5py.File(dst_dir / f"{split}_streams.hdf5", "w") as f_out:
            f_out.create_dataset("data", data=f_in["data"][:], compression="gzip")
            z = ((scales[split][:, k - 1] - mean) / std).astype(np.float32).reshape(-1, 1)
            f_out.create_dataset("pid", data=z, compression="gzip")
        (dst_dir / "file_index.npy").write_bytes((src_dir / "file_index.npy").read_bytes())

    np.savez(dst_root / f"eigenvalue_lambda{k}_stats.npz", mean=np.array([mean]), std=np.array([std]))
    (dst_root / INPUT_STATS_NPZ).write_bytes((EIGEN_SRC_ROOT / INPUT_STATS_NPZ).read_bytes())
    print(f"sqrt(lambda{k}) train mean={mean:.4f} std={std:.4f}\nDone: {dst_root}")


# ---------------------------------------------------------------------------
# r2-labels: raw test-split targets for the R^2 reference variance
# ---------------------------------------------------------------------------

R2_LABELS_DOC = """Extracts the test-split targets of a raw dataset, for the R^2 reference variance Var(y_test).

The output, a small sidecar file, stands in for the full raw dataset, so reproduce_paper_results/reproduce_main_figure.ipynb can rebuild the paper's R^2 figure from the per-run bootstrap.csv files alone.
The test split matches `data.py prepare` exactly: the last 20% of the raw dataset (val_end from utils.split_bounds, test = pid[val_end:]).
Anyone who downloads the raw data (e.g. from the paper's Zenodo record) can regenerate the file with the command below.

Usage:
    python src/data.py r2-labels \\
        --input_raw data/raw/streams/prog_mass_reg_dataset_10000.h5 \\
        --output reproduce_paper_results/prog_mass_labels_10000_test.npy
"""


def run_r2_labels(args):
    """Runs the `r2-labels` subcommand: saves the raw test-split targets (pid) of --input_raw to --output as .npy and prints their variance.

    Returns nothing.

    `args`: the parsed `r2-labels` command line.
    """
    with h5py.File(args.input_raw, 'r') as f:
        y = f['pid'][:].ravel()
    val_end = split_bounds(y.shape[0])[1]
    test_labels = y[val_end:]
    np.save(args.output, test_labels)
    print(f"Extracted {test_labels.shape[0]} test-split labels from {args.input_raw} -> {args.output}")
    print(f"Var(y_test) = {np.var(test_labels):.6f}")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    """Parses the command line, and checks that `prepare` has the flags its mode needs.

    Returns the argparse Namespace, with `func` set to the subcommand's run function.

    `argv`: the argument list, or None for sys.argv.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="process a raw dataset into split files, or draw a raw proxy")
    prep.add_argument('--input_raw', type=str, help="Raw HDF5 to process: a raw stream file or a raw proxy file")
    prep.add_argument('--output_dir', type=str,
                      help="Data folder to write, e.g. data/processed/streams/prog_mass_3d_x_y_z_40 (the scripts write to a temporary folder and move it into place)")
    prep.add_argument('--dataset_size', type=int, choices=VALID_DATASET_SIZES, required=True)
    prep.add_argument('--task', type=str, choices=list(TASKS), default=DEFAULT_TASK,
                      help="Regression task: sets the output folder prefix")
    prep.add_argument('--target_columns', type=str, choices=['3d_x_y_z', *PROXY_TARGET_COLUMN])
    prep.add_argument('--shared_test_raw', type=str, default=None,
                      help=f"Raw HDF5 of the size-{EVAL_DATASET_SIZE} dataset. With a real-stream "
                           f"--target_columns, also writes its test split, with inputs normalized with "
                           f"this dataset's input stats, to <output_dir>/{shared_test_dirname()}/ for the "
                           f"shared-test evaluation")
    prep.add_argument('--generate_proxy', type=str, choices=list(PROXY_SHAPES), default=None,
                      help="Instead of processing, draw this raw proxy (--dataset_size point clouds) "
                           "and write it to --output_raw")
    prep.add_argument('--output_raw', type=str, default=None, help="Output HDF5 of --generate_proxy")
    prep.add_argument('--num_particles', type=int, default=4000,
                      help="Points per cloud of --generate_proxy (4000, as in the real streams)")
    prep.add_argument('--seed', type=int, default=0,
                      help="Base seed of --generate_proxy, combined with the proxy's seed tag")
    prep.set_defaults(func=run_prepare)

    eig = sub.add_parser("eigen-proxy", help="build the stream-eigenvalue proxy",
                         description=EIGEN_PROXY_DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    eig.add_argument("--index", type=int, choices=(1, 2, 3), required=True, help="which lambda: 1 = largest")
    eig.add_argument("--out_root", type=Path, default=REPO_ROOT,
                     help="repo-like root to write into (default: the repo itself)")
    eig.add_argument("--input_raw", type=Path, default=EIGEN_RAW_H5,
                     help="raw HDF5 the 10000-size finetune data was made from (default: %(default)s)")
    eig.set_defaults(func=run_eigen_proxy)

    r2 = sub.add_parser("r2-labels", help="extract the raw test-split targets for R^2",
                        description=R2_LABELS_DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    r2.add_argument('--input_raw', type=str, required=True,
                    help="Path to the raw prog_mass_reg_dataset_<N>.h5 file")
    r2.add_argument('--output', type=str, required=True,
                    help="Output .npy path for the extracted test-split labels")
    r2.set_defaults(func=run_r2_labels)

    args = parser.parse_args(argv)
    if args.command == "prepare":
        if args.generate_proxy:
            if not args.output_raw:
                prep.error("--generate_proxy needs --output_raw")
        elif not (args.input_raw and args.target_columns and args.output_dir):
            prep.error("processing needs --input_raw, --target_columns and --output_dir")
    return args


def main():
    """Runs the subcommand named on the command line.

    Returns nothing.
    """
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
