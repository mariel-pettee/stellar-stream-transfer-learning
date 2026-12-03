"""Prepares one dataset's training data: the real streams or a synthetic proxy for OmniLearned, or the real streams for DeepSets.

It also draws the raw synthetic proxies (--generate_proxy), which it then processes like the raw stream files.
The OmniLearned data is split 3:1:1 into train/val/test in stream order, with inputs normalized and targets z-scored with train-split statistics (the real streams' test target stays raw).
It is run by scripts/prepare_data_omnilearned.sh, scripts/prepare_data_proxy_pretrain.sh and scripts/prepare_data_deepsets.sh.
"""
import argparse
import h5py
import numpy as np
from pathlib import Path
import time
import datetime
from tqdm import tqdm
import sys
import zlib
from exp_paths import (DEFAULT_TASK, EVAL_DATASET_SIZE, INPUT_STATS_NPZ, TARGET_STATS_NPZ, TASKS, VALID_DATASET_SIZES,
                       compute_input_stats, dataset_key, load_input_stats, shared_test_dirname)

# The --target_columns of the real streams (the downstream tasks, not the proxies), whose inputs are the x, y, z columns of the raw Cartesian_data.
REAL_STREAM_COLUMNS = ('3d_x_y_z',)
XYZ_COLUMNS = [0, 1, 2]


def parse_args():
    """Parses the command line, and exits for a DeepSets request on a proxy, which has no DeepSets data.

    Returns the argparse Namespace.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_raw', type=str, help="Raw HDF5 to process: a raw stream file or a raw proxy file")
    parser.add_argument('--output_dir', type=str,
                        help="Data folder to write, e.g. data/processed/prog_mass_3d_x_y_z_40 (the scripts write to a temporary folder and move it into place)")
    parser.add_argument('--dataset_size', type=int, choices=VALID_DATASET_SIZES, required=True)
    parser.add_argument('--target_model', type=str, choices=['deepsets', 'omnilearned'])
    parser.add_argument('--task', type=str, choices=list(TASKS), default=DEFAULT_TASK,
                        help="Regression task: sets the output folder prefix and the DeepSets label key")
    parser.add_argument('--target_columns', type=str, choices=['3d_x_y_z', *PROXY_TARGET_COLUMN])
    parser.add_argument('--shared_test_raw', type=str, default=None,
                        help=f"Raw HDF5 of the size-{EVAL_DATASET_SIZE} dataset. With a real-stream "
                             f"--target_columns, also writes its test split, with inputs normalized with "
                             f"this dataset's input stats, to <output_dir>/{shared_test_dirname()}/ for the "
                             f"shared-test evaluation")
    parser.add_argument('--generate_proxy', type=str, choices=list(PROXY_SHAPES), default=None,
                        help="Instead of processing, draw this raw proxy (--dataset_size point clouds) "
                             "and write it to --output_raw")
    parser.add_argument('--output_raw', type=str, default=None, help="Output HDF5 of --generate_proxy")
    parser.add_argument('--num_particles', type=int, default=4000,
                        help="Points per cloud of --generate_proxy (4000, as in the real streams)")
    parser.add_argument('--seed', type=int, default=0,
                        help="Base seed of --generate_proxy, combined with the proxy's seed tag")

    args = parser.parse_args()
    if args.generate_proxy:
        if not args.output_raw:
            parser.error("--generate_proxy needs --output_raw")
        return args
    if not (args.input_raw and args.target_model and args.target_columns and args.output_dir):
        parser.error("processing needs --input_raw, --target_model, --target_columns and --output_dir")
    if args.target_model == 'deepsets' and args.target_columns not in REAL_STREAM_COLUMNS:
        print(f"[INFO] Skipping: DeepSets data exists only for the real streams, not columns='{args.target_columns}'.")
        sys.exit(0)

    return args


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

def process_deepsets(input_raw, output_dir, label_key):
    """Copies every stream's raw x, y, z coordinates and target into DeepSets' data file.

    Returns nothing; writes <output_dir>/deepsets_dataset.h5.

    Nothing is split or normalized here: dataset.py splits the streams and normalizes them on the fly with train-split statistics.

    `input_raw`: the raw HDF5 path.
    `output_dir`: the data folder.
    `label_key`: the name of the target dataset in the output, from TASKS (e.g. Log_Prog_Mass).
    """
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)
    output_file = p / "deepsets_dataset.h5"
    with h5py.File(input_raw, 'r') as f:
        raw_data = f['Cartesian_data'][:, :, XYZ_COLUMNS]
        pid_reg_ds = f['pid'][:]

    with h5py.File(output_file, 'w') as out_f:
        out_f.create_dataset('raw_data', data=raw_data, compression="gzip")
        out_f.create_dataset(label_key, data=pid_reg_ds, compression="gzip")
    print(f"Created {output_file} with raw_data of {raw_data.shape} and pid_reg_ds of {pid_reg_ds.shape}")

def standardize_target(y, split, output_dir):
    """z-scores a real-stream target with the train split's mean and population std, which the train split saves to streams/target_stats.npz.

    Returns the z-scored target, or y unchanged for the test split.

    The test split keeps the raw target: training never reads it, and predictions are mapped back with these stats before scoring (as sklearn's TransformedTargetRegressor does), so every reported number is in raw units.

    `y`: the split's targets.
    `split`: 'train', 'val' or 'test'; val needs the train split processed first (FileNotFoundError otherwise).
    `output_dir`: the data folder, holding streams/.
    """
    stats_file = Path(output_dir) / "streams" / TARGET_STATS_NPZ
    if split == 'test':
        return y
    if split == 'train':
        mean, std = float(np.mean(y)), float(np.std(y))
        np.savez(stats_file, mean=mean, std=std)
        print(f"Train target - Mean: {mean:.6f}, Std: {std:.6f} (saved to {stats_file})")
    else:
        if not stats_file.exists():
            raise FileNotFoundError(f"Cannot find {stats_file}. Please process 'train' split first!")
        stats = np.load(stats_file)
        mean, std = float(stats['mean']), float(stats['std'])
    return (y - mean) / std


def standardize_input(x, split, output_dir):
    """Normalizes an x, y, z input array with the train split's statistics (exp_paths.compute_input_stats), which the train split saves to streams/input_stats.npz.

    Returns the normalized array, in x's dtype.

    Each axis is shifted by its own train mean, and all three are divided by one shared length scale.
    The statistics are dataset-wide, never per point cloud, so each cloud keeps its overall size, shape and position (a proxy's target is its size).
    Unlike the target, the test split is transformed too, because a model has to see test inputs on the scale it was trained on.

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
        if not stats_file.exists():
            raise FileNotFoundError(f"Cannot find {stats_file}. Please process 'train' split first!")
        mean, std = load_input_stats(stats_file)
    return ((x - mean) / std).astype(x.dtype)


def write_shared_test(eval_raw, output_dir):
    """Writes the size-EVAL_DATASET_SIZE dataset's test split as the shared-test copy this dataset's models are scored on.

    Returns nothing; writes test_streams.hdf5 and file_index.npy to <output_dir>/shared_test<N>/streams/test/, and raises ValueError if eval_raw does not hold EVAL_DATASET_SIZE streams.

    The inputs are normalized with this dataset's own input stats, and the target stays raw (predictions are mapped back to it).
    The split boundary, the last 20% of the streams, is the same as in process_omnilearned.

    `eval_raw`: the raw HDF5 of the size-EVAL_DATASET_SIZE dataset.
    `output_dir`: this dataset's data folder, whose streams/input_stats.npz must already exist.
    """
    with h5py.File(eval_raw, 'r') as f:
        n_streams = int(f['pid'].shape[0])
        if n_streams != EVAL_DATASET_SIZE:
            raise ValueError(f"--shared_test_raw has {n_streams} streams, expected {EVAL_DATASET_SIZE}: {eval_raw}")
        start = int(n_streams * 0.8)
        data = f['Cartesian_data'][start:, :, XYZ_COLUMNS]
        pid = f['pid'][start:]

    mean, std = load_input_stats(Path(output_dir) / "streams" / INPUT_STATS_NPZ)
    data = ((data - mean) / std).astype(data.dtype)

    p = Path(output_dir) / shared_test_dirname() / "streams" / "test"
    p.mkdir(parents=True, exist_ok=True)
    with h5py.File(p / "test_streams.hdf5", 'w') as out_f:
        out_f.create_dataset('data', data=data, compression="gzip")
        out_f.create_dataset('pid', data=pid, compression="gzip")
        out_f.create_dataset('original_idx', data=np.arange(start, n_streams))
    np.save(p / "file_index", np.vstack((np.zeros(len(pid), dtype=int), np.arange(len(pid)))).T)
    print(f"Created {p / 'test_streams.hdf5'}: shared test split, indices {start} to {n_streams - 1}")


def _random_rotation(rng):
    """Draws a random 3D rotation: Rz @ Ry @ Rx, with the three angles uniform in [0, 2*pi).

    Returns the 3x3 rotation matrix.

    `rng`: the proxy's numpy Generator.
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


# Each _draw_* function draws one point cloud of a synthetic proxy.
# Each returns (targets, points): the shape's parameters, and the (n, 3) point cloud.

def _draw_cube(rng, n):
    """A cube of edge a, uniform inside, randomly rotated; target a."""
    a = rng.uniform(0.5, 50.0)
    points = rng.uniform(-a / 2.0, a / 2.0, size=(n, 3))
    return [a], points @ _random_rotation(rng).T


def _draw_bounded_ball(rng, n):
    """A ball of radius r, uniform inside (directions from normalized Gaussians, radii r * U^(1/3)); target r."""
    r = rng.uniform(0.5, 30.0)
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = r * rng.uniform(0.0, 1.0, size=n) ** (1.0 / 3.0)
    return [r], dirs * radii[:, None]


def _draw_gaussian_ball(rng, n):
    """An isotropic Gaussian with the same sigma on all three axes; target sigma."""
    sigma = rng.uniform(0.5, 30.0)
    return [sigma], rng.normal(0.0, sigma, size=(n, 3))


def _draw_box(rng, n):
    """A box of semi-edges a > b > c, uniform inside, randomly rotated; targets a, b, c.

    Its ranges are bounded_ellipsoid's, so box vs bounded_ellipsoid is a clean cornered-vs-smooth ablation with the same maximum extent per axis.
    """
    a = rng.uniform(10.0, 30.0)
    b = rng.uniform(1.0, 5.0)
    c = rng.uniform(0.1, 2.0)
    points = np.stack([
        rng.uniform(-a, a, n),
        rng.uniform(-b, b, n),
        rng.uniform(-c, c, n),
    ], axis=1)
    return [a, b, c], points @ _random_rotation(rng).T


def _draw_bounded_ellipsoid(rng, n):
    """An ellipsoid of semi-axes a > b > c, uniform inside, randomly rotated; targets a, b, c.

    Points are uniform in the unit ball, then scaled per axis, which keeps them uniform because a diagonal scaling has a constant Jacobian.
    Its ranges are gaussian_ellipsoid's, so the two are a clean hard-vs-soft ablation.
    """
    a = rng.uniform(10.0, 30.0)
    b = rng.uniform(1.0, 5.0)
    c = rng.uniform(0.1, 2.0)
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = rng.uniform(0.0, 1.0, size=n) ** (1.0 / 3.0)
    points = dirs * radii[:, None] * np.array([a, b, c])
    return [a, b, c], points @ _random_rotation(rng).T


def _draw_gaussian_ellipsoid(rng, n):
    """A Gaussian with sigma_x > sigma_y > sigma_z, randomly rotated; targets sigma_x, sigma_y, sigma_z."""
    sigma_x = rng.uniform(10.0, 30.0)
    sigma_y = rng.uniform(1.0, 5.0)
    sigma_z = rng.uniform(0.1, 2.0)
    x = rng.normal(0, sigma_x, n)
    y = rng.normal(0, sigma_y, n)
    z = rng.normal(0, sigma_z, n)
    points = np.vstack((x, y, z)).T
    return [sigma_x, sigma_y, sigma_z], points @ _random_rotation(rng).T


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


def standardize_proxy_target(y, column, split, stats_file):
    """z-scores a proxy's targets with the train split's mean and population std, in every split, then keeps one column.

    Returns the z-scored target, of shape (n, 1) if `column` is set, else y's shape.

    The train statistics are computed over every target column, and only then sliced to `column`, so they are the same numbers as before the column was dropped.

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
        if not stats_file.exists():
            raise FileNotFoundError(f"Cannot find {stats_file}. Please process 'train' split first!")
        stats = np.load(stats_file)
        mean, std = stats['mean'], stats['std']
    if column is not None:
        y = y[:, column:column + 1]
    return (y - mean) / std


def process_omnilearned(input_raw, output_dir, target_columns):
    """Writes OmniLearned's train/val/test splits (3:1:1, in stream order) of the real streams or of a proxy.

    Returns nothing; writes, for each split, <output_dir>/streams/<split>/<split>_streams.hdf5 (data, pid, original_idx) and file_index.npy, plus the stats files.

    Both read the x, y, z columns and the targets of input_raw, and normalize every split's inputs with standardize_input.
    The real streams' target is z-scored with standardize_target (the test split keeps the raw target).
    A proxy's target is z-scored in all three splits with standardize_proxy_target, with train-split statistics saved to streams/<name without 3d_proxy_>_stats.npz.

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
        train_split = int(num_streams * 0.6)
        val_split = int(num_streams * 0.8)
        ranges = [
            ('train', 0, train_split),
            ('val', train_split, val_split),
            ('test', val_split, num_streams)
        ]

        for name, start, end in ranges:
            p = Path(output_dir) / "streams" / name
            p.mkdir(parents=True, exist_ok=True)
            output_filename = p / f"{name}_streams.hdf5"

            sub_data = cart_ds[start:end, :, XYZ_COLUMNS]
            sub_pid_reg = pid_reg_ds[start:end]
            if target_columns in REAL_STREAM_COLUMNS:
                sub_pid_reg = standardize_target(sub_pid_reg, name, output_dir)
            else:
                sub_pid_reg = standardize_proxy_target(sub_pid_reg, column, name, proxy_stats_file)
            sub_data = standardize_input(sub_data, name, output_dir)
            with h5py.File(output_filename, 'w') as out_f:
                out_f.create_dataset('data', data=sub_data, compression="gzip")
                out_f.create_dataset('pid', data=sub_pid_reg, compression="gzip")
                out_f.create_dataset('original_idx', data=np.arange(start, end))
            print(f"Created {output_filename}: pid shape {sub_pid_reg.shape}, indices {start} to {end-1}")

            file_index_array = np.vstack((np.zeros(end - start, dtype=int), np.arange(end - start, dtype=int))).T
            np.save(p / "file_index", file_index_array)
            print(f"Created {p / 'file_index.npy'}: file_index_array shape {file_index_array.shape}")

if __name__ == "__main__":
    args = parse_args()
    if args.generate_proxy:
        generate_raw_proxy(args.generate_proxy, args.dataset_size, args.num_particles, args.output_raw, args.seed)
        sys.exit(0)

    start_time = time.time()
    start_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[*] Processing started at: {start_timestamp}")
    validate_input_raw_size(args.input_raw, args.dataset_size)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[*] Output directory: {output_dir}")

    if args.target_model == 'deepsets':
        process_deepsets(args.input_raw, output_dir, TASKS[args.task]["label_key"])
    elif "omni" in args.target_model:
        process_omnilearned(args.input_raw, output_dir, args.target_columns)
        if args.shared_test_raw and args.target_columns in REAL_STREAM_COLUMNS:
            write_shared_test(args.shared_test_raw, output_dir)

    end_time = time.time()
    total_duration = end_time - start_time
    formatted_time = str(datetime.timedelta(seconds=int(total_duration)))
    
    print("-" * 50)
    print(
        f"Data preparation for {args.target_model} "
        f"with {dataset_key(args.target_columns, args.dataset_size, args.task)} finished!"
    )
    print(f"Total time elapsed: {formatted_time} (Total {total_duration:.2f} seconds)")
    print("-" * 50)
