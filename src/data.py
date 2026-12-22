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
                   padding_mask, random_rotation, shared_test_dirname, split_bounds, sqrt_eigenvalues)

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


# ---------------------------------------------------------------------------
# CosmoBench pretraining datasets (Figure 2 of the paper)
# ---------------------------------------------------------------------------
# Ported from far_transfer's scripts/python/generate_toy_datasets.py. Unlike the shapes above, a cloud has a
# variable number of points (200-2000, or the live cells of a cellular automaton), and generate_raw_proxy
# zero-pads it to TOY_MAX_POINTS. These clouds are not rotated. Each has 2 targets. far_transfer scales most
# targets linearly into about [0, 1]; here they are kept in their own units, because `prepare` z-scores them.

TOY_MAX_POINTS = 5000


def _toy_num_points(rng):
    """Draws the number of points of one cloud, uniform in 200..2000."""
    return int(rng.integers(200, 2001))


def _cap_points(points, n, rng):
    """Keeps at most n of the points, chosen at random without replacement."""
    if len(points) > n:
        points = points[rng.choice(len(points), n, replace=False)]
    return points


def _draw_random_points(rng, n):
    """Points uniform in [0, L]^3; targets log(number of points), L."""
    box = rng.uniform(10, 100)
    m = _toy_num_points(rng)
    return [np.log(m), box], rng.uniform(0, box, size=(m, 3))


def _draw_gaussian_iso(rng, n):
    """An isotropic Gaussian of width sigma, shifted by cx along x; targets sigma, cx."""
    sigma = rng.uniform(1, 50)
    cx = rng.uniform(0, 100)
    points = rng.standard_normal(size=(_toy_num_points(rng), 3)) * sigma
    points[:, 0] += cx
    return [sigma, cx], points


def _draw_gaussian_aniso(rng, n):
    """An axis-aligned Gaussian with widths sigma_x, sigma_y, sigma_z; targets sigma_x, sigma_y."""
    sigmas = rng.uniform(1, 50, size=3)
    points = rng.standard_normal(size=(_toy_num_points(rng), 3)) * sigmas
    return [sigmas[0], sigmas[1]], points


def _draw_sphere_shell(rng, n):
    """A spherical shell of outer radius R, with radii uniform in [R (1 - t), R]; targets R, t."""
    radius = rng.uniform(10, 100)
    thickness = rng.uniform(0.01, 1.0)
    m = _toy_num_points(rng)
    radii = rng.uniform(radius * (1.0 - thickness), radius, size=m)
    dirs = rng.standard_normal(size=(m, 3))
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs /= np.where(norms > 0, norms, 1.0)
    return [radius, thickness], dirs * radii[:, None]


CA_GRID = 16       # cells per side of the cellular automaton's periodic grid
CA_SUBCELL = 4     # counts-in-cells sub-cube size, in cells


def _draw_cellular_automata(rng, n):
    """The live cells of a 3D cellular automaton (Moore neighbourhood, rules B5-7/S4-7) on a periodic CA_GRID^3 grid.

    The grid starts with fill fraction p in [0.1, 0.5] and runs T in 1..20 steps; a run that ends with fewer than
    50 live cells is redrawn, up to 30 times. Targets: the final fill fraction rho, and the counts-in-cells
    variance over mean of the CA_SUBCELL^3 sub-cubes.
    """
    from scipy.ndimage import convolve
    kernel = np.ones((3, 3, 3), dtype=np.int32)
    p = rng.uniform(0.1, 0.5)
    steps = int(rng.integers(1, 21))
    for _ in range(30):
        grid = (rng.uniform(size=(CA_GRID,) * 3) < p).astype(np.uint8)
        for _ in range(steps):
            neighbours = convolve(grid.astype(np.int32), kernel, mode="wrap") - grid
            born = (grid == 0) & np.isin(neighbours, (5, 6, 7))
            survive = (grid == 1) & np.isin(neighbours, (4, 5, 6, 7))
            grid = (born | survive).astype(np.uint8)
        points = np.argwhere(grid).astype(np.float64)
        if len(points) >= 50:
            break
    if len(points) == 0:
        points = np.full((1, 3), CA_GRID / 2.0)
    rho = grid.sum() / CA_GRID ** 3
    k = CA_GRID // CA_SUBCELL
    counts = grid.reshape(k, CA_SUBCELL, k, CA_SUBCELL, k, CA_SUBCELL).sum(axis=(1, 3, 5)).astype(np.float64)
    var_over_mean = counts.var() / counts.mean() if counts.mean() > 0 else 0.0
    return [rho, var_over_mean], _cap_points(points, n, rng)


LOGNORMAL_GRID = 32


def _draw_lognormal(rng, n):
    """Points sampled from a log-normal density field, like the large-scale structure of CAMELS-SAM and Quijote.

    A Gaussian random field on a periodic LOGNORMAL_GRID^3 grid with power spectrum P(k) ~ k^n_spec is scaled to
    log-std sigma and exponentiated to a mean-1 density; 200-2000 points are drawn from it (multinomial over the
    cells, uniform inside a cell). Targets sigma in [0.5, 3], n_spec in [-3, -1].
    """
    g = LOGNORMAL_GRID
    sigma = rng.uniform(0.5, 3.0)
    n_spec = rng.uniform(-3.0, -1.0)
    ki = np.fft.fftfreq(g) * g
    k2 = ki[:, None, None] ** 2 + ki[None, :, None] ** 2 + ki[None, None, :] ** 2
    k2[0, 0, 0] = 1.0
    amplitude = k2 ** (n_spec / 2.0)
    amplitude[0, 0, 0] = 0.0
    noise = rng.standard_normal((g, g, g)) + 1j * rng.standard_normal((g, g, g))
    field = np.fft.ifftn(noise * np.sqrt(amplitude / 2.0)).real
    if field.std() > 0:
        field = field / field.std() * sigma
    density = np.exp(field - sigma ** 2 / 2.0).ravel()
    counts = rng.multinomial(_toy_num_points(rng), density / density.sum())
    cells = np.repeat(np.arange(g ** 3), counts)
    if len(cells) == 0:
        cells = np.array([g ** 3 // 2])
    points = np.stack(np.unravel_index(cells, (g, g, g)), axis=1) + rng.uniform(0, 1, size=(len(cells), 3))
    return [sigma, n_spec], _cap_points(points, n, rng)


# JetClass: 4 of the ROOT files in the validation tar of Zenodo record 6619768. Each cloud is the (px, py, pz)
# of one jet's constituents; targets jet pT clipped to [500, 1000] GeV and soft-drop mass clipped to [0, 400] GeV.
JETCLASS_ZENODO_RECORD = "6619768"
JETCLASS_TAR = "JetClass_Pythia_val_5M.tar"
JETCLASS_FILES = ("val_5M/HToBB_120.root", "val_5M/ZToQQ_124.root",
                  "val_5M/ZJetsToNuNu_120.root", "val_5M/WToQQ_124.root")
# ShapeNet55: ~52k CAD shapes of 8192 points each, from the Hugging Face dataset below. Each cloud is a random
# 200-2000 of a shape's points; targets the bounding-box diagonal (clipped to 3) and the aspect ratio
# (shortest over longest bounding-box edge).
SHAPENET_HF_REPO = "jxie/shapenet55"
DOWNLOAD_DIR = REPO_ROOT / "data/raw/downloads"


def _download_jetclass(download_dir):
    """Downloads the JETCLASS_FILES (about 0.4 GB each) from the Zenodo tar, unless they are already there.

    The tar is streamed, and only the needed members are written. Returns their local paths.
    """
    import tarfile
    import requests
    out_dir = Path(download_dir) / "jetclass"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / Path(name).name for name in JETCLASS_FILES]
    missing = {name for name, path in zip(JETCLASS_FILES, paths) if not path.exists()}
    if not missing:
        return paths
    print(f"Downloading {len(missing)} JetClass file(s) from Zenodo record {JETCLASS_ZENODO_RECORD} into {out_dir}", flush=True)
    meta = requests.get(f"https://zenodo.org/api/records/{JETCLASS_ZENODO_RECORD}", timeout=60).json()
    url = next(f["links"]["self"] for f in meta["files"] if f["key"] == JETCLASS_TAR)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = True
        with tarfile.open(fileobj=resp.raw, mode="r|") as tar:
            for member in tar:
                if member.name not in missing:
                    continue
                print(f"  {member.name} ({member.size / 1e6:.0f} MB)", flush=True)
                src = tar.extractfile(member)
                tmp = out_dir / (Path(member.name).name + ".tmp")
                with open(tmp, "wb") as dst:
                    while chunk := src.read(1 << 24):
                        dst.write(chunk)
                tmp.replace(out_dir / Path(member.name).name)
                missing.discard(member.name)
                if not missing:
                    break
    if missing:
        raise RuntimeError(f"{sorted(missing)} not found in {JETCLASS_TAR}")
    return paths


def _download_shapenet(download_dir):
    """Downloads the ShapeNet55 parquet shards from Hugging Face, unless they are already there. Returns their local paths.

    Plain HTTP downloads, not huggingface_hub: its file locks fail on the CFS file system (OSError 524).
    """
    import requests
    out_dir = Path(download_dir) / "shapenet"
    out_dir.mkdir(parents=True, exist_ok=True)
    listing = requests.get(f"https://huggingface.co/api/datasets/{SHAPENET_HF_REPO}/tree/main/data", timeout=60).json()
    paths = []
    for remote in sorted(f["path"] for f in listing if f["path"].endswith(".parquet")):
        local = out_dir / Path(remote).name
        if not local.exists():
            print(f"Downloading {SHAPENET_HF_REPO}/{remote} into {out_dir}", flush=True)
            tmp = local.with_name(local.name + ".tmp")
            url = f"https://huggingface.co/datasets/{SHAPENET_HF_REPO}/resolve/main/{remote}"
            with requests.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as dst:
                    for chunk in resp.iter_content(1 << 24):
                        dst.write(chunk)
            tmp.replace(local)
        paths.append(local)
    return paths


def _load_jetclass(rng, num_shapes, num_particles, download_dir):
    """Draws num_shapes jets, the same number from each JetClass file, in random order. Returns (targets, data)."""
    import awkward as ak
    import uproot
    paths = _download_jetclass(download_dir)
    per_file = -(-num_shapes // len(paths))
    data_parts, target_parts = [], []
    for path in paths:
        print(f"Reading {path.name}")
        jets = uproot.open(path)["tree"].arrays(["part_px", "part_py", "part_pz", "jet_pt", "jet_sdmass"], library="ak")
        jets = jets[rng.choice(len(jets), size=per_file, replace=False)]
        data_parts.append(np.stack(
            [ak.to_numpy(ak.fill_none(ak.pad_none(jets[c], num_particles, clip=True), 0.0)).astype(np.float32)
             for c in ("part_px", "part_py", "part_pz")], axis=-1))
        target_parts.append(np.stack([np.clip(ak.to_numpy(jets.jet_pt), 500.0, 1000.0),
                                      np.clip(ak.to_numpy(jets.jet_sdmass), 0.0, 400.0)], axis=1))
    data, targets = np.concatenate(data_parts), np.concatenate(target_parts)
    keep = rng.permutation(len(data))[:num_shapes]
    return targets[keep], data[keep]


def _load_shapenet(rng, num_shapes, num_particles, download_dir):
    """Draws num_shapes distinct ShapeNet55 shapes, in random order, and 200-2000 points of each. Returns (targets, data)."""
    import pyarrow.parquet as pq
    paths = _download_shapenet(download_dir)
    sizes = [pq.ParquetFile(p).metadata.num_rows for p in paths]
    chosen = rng.choice(sum(sizes), size=num_shapes, replace=False)
    slot = {int(row): i for i, row in enumerate(chosen)}
    data = np.zeros((num_shapes, num_particles, 3), dtype=np.float32)
    targets = np.zeros((num_shapes, 2), dtype=np.float32)
    row = 0
    for path in tqdm(paths, desc="Reading ShapeNet55"):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=500, columns=["inputs"]):
            for record in batch.to_pylist():
                if row in slot:
                    shape = np.asarray(record["inputs"], dtype=np.float32)
                    extents = shape.max(axis=0) - shape.min(axis=0)
                    m = min(_toy_num_points(rng), len(shape), num_particles)
                    i = slot[row]
                    data[i, :m] = shape[rng.choice(len(shape), size=m, replace=False)]
                    targets[i] = [min(np.linalg.norm(extents), 3.0), extents.min() / extents.max()]
                row += 1
    return targets, data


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
    # The CosmoBench pretraining datasets (Figure 2).
    "3d_proxy_random_points":      ("3d_proxy_random_points",     ["log_n", "box_size"], _draw_random_points),
    "3d_proxy_gaussian_iso":       ("3d_proxy_gaussian_iso",      ["sigma", "cx"], _draw_gaussian_iso),
    "3d_proxy_gaussian_aniso":     ("3d_proxy_gaussian_aniso",    ["sigma_x", "sigma_y"], _draw_gaussian_aniso),
    "3d_proxy_sphere_shell":       ("3d_proxy_sphere_shell",      ["radius", "thickness"], _draw_sphere_shell),
    "3d_proxy_cellular_automata":  ("3d_proxy_cellular_automata", ["rho", "cic_var_over_mean"], _draw_cellular_automata),
    "3d_proxy_lognormal":          ("3d_proxy_lognormal",         ["sigma", "n_spec"], _draw_lognormal),
}

# The proxies drawn from a downloaded catalog instead of point by point: name -> (seed tag, target names, load
# function). A load function takes (rng, num_shapes, num_particles, download_dir) and returns (targets, data).
PROXY_CATALOGS = {
    "3d_proxy_jetclass": ("3d_proxy_jetclass", ["jet_pt", "jet_sdmass"], _load_jetclass),
    "3d_proxy_shapenet": ("3d_proxy_shapenet", ["bbox_diagonal", "aspect_ratio"], _load_shapenet),
}

# Points per cloud of the proxies whose clouds are zero-padded; the others have NUM_PARTICLES points.
NUM_PARTICLES = 4000
PROXY_NUM_PARTICLES = {name: TOY_MAX_POINTS for name in (
    "3d_proxy_random_points", "3d_proxy_gaussian_iso", "3d_proxy_gaussian_aniso", "3d_proxy_sphere_shell",
    "3d_proxy_cellular_automata", "3d_proxy_lognormal", *PROXY_CATALOGS)}

# The column of a proxy's targets that pretraining uses; None keeps the only one.
# The anisotropic shapes keep column 0, their longest axis, so every proxy has one target.
PROXY_TARGET_COLUMN = {
    "3d_proxy_cube":               None,
    "3d_proxy_bounded_ball":       None,
    "3d_proxy_gaussian_ball":      None,
    "3d_proxy_box":                0,
    "3d_proxy_bounded_ellipsoid":  0,
    "3d_proxy_gaussian_ellipsoid": 0,
    # The CosmoBench pretraining datasets keep both targets.
    **{name: None for name in PROXY_NUM_PARTICLES},
}


def generate_raw_proxy(name, num_shapes, num_particles, output, seed=0):
    """Draws a synthetic proxy's point clouds and targets, in raw units, in the layout of the raw stream files.

    Returns nothing; writes `output` with Cartesian_data (num_shapes, num_particles, 3) and pid (num_shapes, n_targets), both float32, and the target names as pid's 'columns' attribute.

    The proxy's generator is seeded with `seed` and the crc32 of its seed tag, so a rerun reproduces the file and no two proxies share random numbers.

    A cloud with fewer than num_particles points is zero-padded; `prepare` keeps the padding rows at zero.

    `name`: a key of PROXY_SHAPES or PROXY_CATALOGS (a catalog is downloaded into DOWNLOAD_DIR first, if needed).
    `num_shapes`: the number of point clouds.
    `num_particles`: the points per cloud (4,000, as in the real streams), or the padded size; None gives the
        proxy's PROXY_NUM_PARTICLES entry, else NUM_PARTICLES.
    `output`: the HDF5 path.
    `seed`: the base seed.
    """
    if num_particles is None:
        num_particles = PROXY_NUM_PARTICLES.get(name, NUM_PARTICLES)
    if name in PROXY_CATALOGS:
        seed_tag, target_names, load = PROXY_CATALOGS[name]
        rng = np.random.default_rng([seed, zlib.crc32(seed_tag.encode())])
        targets, data = load(rng, num_shapes, num_particles, DOWNLOAD_DIR)
        targets, data = np.asarray(targets, dtype=np.float32), np.asarray(data, dtype=np.float32)
    else:
        seed_tag, target_names, draw = PROXY_SHAPES[name]
        rng = np.random.default_rng([seed, zlib.crc32(seed_tag.encode())])
        data = np.zeros((num_shapes, num_particles, 3), dtype=np.float32)
        targets = np.zeros((num_shapes, len(target_names)), dtype=np.float32)
        for i in tqdm(range(num_shapes), desc=f"Generating {name}"):
            targets[i], points = draw(rng, num_particles)
            data[i, :len(points)] = points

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

    Returns the normalized array, in x's dtype. Padding rows (utils.padding_mask) stay zero.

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
    out = ((x - mean) / std).astype(x.dtype)
    out[padding_mask(x)] = 0
    return out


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
    prep.add_argument('--generate_proxy', type=str, choices=[*PROXY_SHAPES, *PROXY_CATALOGS], default=None,
                      help="Instead of processing, draw this raw proxy (--dataset_size point clouds) "
                           "and write it to --output_raw")
    prep.add_argument('--output_raw', type=str, default=None, help="Output HDF5 of --generate_proxy")
    prep.add_argument('--num_particles', type=int, default=None,
                      help=f"Points per cloud of --generate_proxy (default {NUM_PARTICLES}, as in the real streams; "
                           f"{TOY_MAX_POINTS}, zero-padded, for the CosmoBench pretraining datasets)")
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
