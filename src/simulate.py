"""Simulates the raw stellar-stream datasets of the two regression tasks with gala.

Subcommands:
    prog_mass   streams of random progenitors in the Milky Way; the target is log10 of the progenitor's stellar mass.
    subhalo     GD-1-like streams perturbed by a dark-matter subhalo; the target is log10 of the subhalo's mass within 10 pc.

Both run in parallel with a multiprocessing pool on NERSC CPU nodes, and write the HDF5 layout (Cartesian_data / ICRS_data / pid) that data.py prepare reads.
Each task supplies a worker that takes one task tuple and returns None (skip) or (stream_df, props_df, info_str).

Usage example:
    python src/simulate.py prog_mass --num_streams 1000 --output prog_mass_reg_dataset_1000.h5
    python src/simulate.py subhalo --num_streams 1000 --output subhalo_reg_dataset_1000.h5
"""

import functools
print = functools.partial(print, flush=True)

import argparse
import math
import multiprocessing as mp
import os
import random
from collections import deque

import astropy.coordinates as coord
import astropy.units as u
import gala.dynamics as gd
import gala.potential as gp
import h5py
import numpy as np
import pandas as pd
from colossus.cosmology import cosmology
from colossus.halo import concentration, mass_defs
from gala.dynamics import mockstream as ms
from gala.units import galactic
from scipy.interpolate import interp1d
from scipy.spatial.distance import pdist


# ---------------------------------------------------------------------------
# Shared machinery: seeds, parallel loop, particle table, HDF5 writer
# ---------------------------------------------------------------------------

def resolve_num_workers(num_workers=None):
    """Picks the number of worker processes.

    Returns num_workers if given, else $SLURM_CPUS_PER_TASK (set by Slurm on NERSC), else os.cpu_count().

    `num_workers`: an explicit count, or None.
    """
    if num_workers is not None:
        return num_workers
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    return int(slurm_cpus) if slurm_cpus else os.cpu_count()


def seed_iter(base_seed, *task_args):
    """Yields the worker tasks, one per attempt, without end.

    Returns a generator of (seed, *task_args) tuples, with seed = (base_seed * 1_000_003 + attempt) % 2**32 for attempt = 0, 1, 2, ...

    `base_seed`: the dataset's base seed.
    `task_args`: extra arguments appended to every task.
    """
    attempt = 0
    while True:
        # One unique seed per attempt, with base_seed scaled by a large prime to spread the seeds of different base seeds apart.
        seed = (base_seed * 1_000_003 + attempt) % (2**32)
        yield (seed, *task_args)
        attempt += 1


def stream_to_df(stream, stream_id, galactocentric_frame=None):
    """Builds the per-particle table of a gala mock stream.

    Returns a DataFrame with one row per particle: stream_id, the Galactocentric Cartesian phase space (x, y, z, v_x, v_y, v_z) and the ICRS observables (ra, dec, distance, pm_ra_cosdec, pm_dec, radial_velocity).

    `stream`: the gala mock stream.
    `stream_id`: the id written in every row.
    `galactocentric_frame`: the Galactocentric frame of the ICRS transform; None uses astropy's current Galactocentric defaults.
    """
    if galactocentric_frame is None:
        stream_icrs = stream.to_coord_frame(coord.ICRS())
    else:
        stream_icrs = stream.to_coord_frame(coord.ICRS(), galactocentric_frame=galactocentric_frame)

    return pd.DataFrame({
        "stream_id": stream_id,
        "x":  stream.x,
        "y":  stream.y,
        "z":  stream.z,
        "v_x": stream.v_x,
        "v_y": stream.v_y,
        "v_z": stream.v_z,
        "ra":  stream_icrs.ra,
        "dec": stream_icrs.dec,
        "distance": stream_icrs.distance,
        "pm_ra_cosdec": stream_icrs.pm_ra_cosdec,
        "pm_dec": stream_icrs.pm_dec,
        "radial_velocity": stream_icrs.radial_velocity,
    })


def collect_streams(worker, tasks, num_streams, num_workers):
    """Runs worker over tasks in parallel until num_streams are accepted.

    Returns (all_streams, props_df): the list of per-stream particle tables and the concatenated per-stream properties, both renumbered with stream_id 0..num_streams-1.

    The workers are spawned rather than forked, to avoid issues with C extensions on Linux. So `worker` must be a module-level function.
    Results are consumed in task order, so the accepted set (the first num_streams successes in seed order) depends only on the seeds, not on the worker count.
    At most 4 tasks per worker are in flight, topped up as results come in, so every worker stays busy.
    Once enough streams are accepted no more tasks are submitted, and the pool finishes the ones in flight and shuts down with close()/join().
    Stopping early with terminate() instead would kill workers mid-task, and one killed while holding the result queue's lock leaves the main process waiting on it forever.

    `worker`: a function of one task that returns None (skip) or (stream_df, props_df, info_str).
    `tasks`: an iterator of tasks, e.g. from seed_iter.
    `num_streams`: the number of streams to accept.
    `num_workers`: the number of worker processes.
    """
    all_streams = []
    all_props   = []

    generated_count = 0
    attempt_count   = 0

    max_in_flight = 4 * num_workers
    in_flight = deque()   # AsyncResults, oldest (lowest seed) first

    with mp.get_context("spawn").Pool(processes=num_workers) as pool:
        while generated_count < num_streams:
            while len(in_flight) < max_in_flight:
                in_flight.append(pool.apply_async(worker, (next(tasks),)))

            result = in_flight.popleft().get()
            attempt_count += 1

            if result is None:
                continue

            stream_df, props_df, info = result

            # The canonical stream_id is the acceptance order.
            stream_df["stream_id"] = generated_count
            props_df["stream_id"]  = generated_count

            all_streams.append(stream_df)
            all_props.append(props_df)
            generated_count += 1

            print(info)
            print(
                f"[{generated_count}/{num_streams}] "
                f"Stream accepted  (attempts so far: {attempt_count})"
            )

        # The surplus tasks still in flight run to completion; their results are discarded.
        pool.close()
        pool.join()

    print(
        f"\nDone. Generated {generated_count} streams "
        f"from {attempt_count} attempts "
        f"(skip rate: {1 - generated_count/attempt_count:.1%})"
    )

    return all_streams, pd.concat(all_props, ignore_index=True)


def _as_float(x):
    """3.0 * u.kpc -> 3.0 (the value in its own unit); 2 -> 2.0."""
    return x.value if hasattr(x, "value") else float(x)


def save_dataset(output, all_streams, props_df, prop_cols, prop_units, props_key,
                 label_col, log_label):
    """Writes the stream dataset to HDF5, in the layout data.py prepare reads.

    Returns nothing; writes `output` with these datasets, for N streams of T particles:
    - Cartesian_data (N, T, 7): x, y, z, v_x, v_y, v_z, v_total.
    - ICRS_data (N, T, 7): ra, dec, distance, pm_ra_cosdec, pm_dec, radial_velocity, parallax.
    - <props_key> (N, len(prop_cols)), with 'columns' and 'units' attrs.
    - pid (N, 1): the target, props_df[label_col], log10'd if log_label.

    `output`: the HDF5 path.
    `all_streams`, `props_df`: the per-stream particle tables and properties, from collect_streams.
    `prop_cols`: the property columns stored under props_key, in order.
    `prop_units`: {column: unit string}, for the 'units' attr.
    `props_key`: the name of the properties dataset, e.g. prog_properties.
    `label_col`: the property column that becomes the target.
    `log_label`: store log10 of that column instead of its value.
    """
    # ---- build feature arrays ----------------------------------------------
    ICRS_raw_data_list      = []
    Cartesian_raw_data_list = []

    for df in all_streams:
        v_total  = np.sqrt(df["v_x"] ** 2 + df["v_y"] ** 2 + df["v_z"] ** 2)
        parallax = 1.0 / df["distance"]

        Cartesian_raw_data_list.append(
            df.assign(v_total=v_total)[
                ["x", "y", "z", "v_x", "v_y", "v_z", "v_total"]
            ].to_numpy()
        )
        ICRS_raw_data_list.append(
            df.assign(parallax=parallax)[
                ["ra", "dec", "distance", "pm_ra_cosdec", "pm_dec",
                 "radial_velocity", "parallax"]
            ].to_numpy()
        )

    ICRS_raw_data      = np.stack(ICRS_raw_data_list)
    Cartesian_raw_data = np.stack(Cartesian_raw_data_list)

    # ---- build properties array --------------------------------------------
    props_array = np.column_stack([
        props_df[col].apply(_as_float).to_numpy()
        for col in prop_cols
    ])

    # ---- build target (pid) ------------------------------------------------
    label_vals = props_df[label_col].apply(_as_float).to_numpy()
    if log_label:
        label_vals = np.log10(label_vals)
    labels = label_vals.reshape(-1, 1)

    # ---- save to HDF5 ------------------------------------------------------
    with h5py.File(output, "w") as f:
        f.create_dataset("ICRS_data",      data=ICRS_raw_data)
        f.create_dataset("Cartesian_data", data=Cartesian_raw_data)

        ds_props = f.create_dataset(props_key, data=props_array)
        ds_props.attrs["columns"] = prop_cols
        ds_props.attrs["units"]   = [prop_units[c] for c in prop_cols]

        ds_pid = f.create_dataset("pid", data=labels)
        ds_pid.attrs["label_col"]      = label_col
        ds_pid.attrs["log_transformed"] = log_label

    print("\nDataset saved to:", output)
    print(f"  ICRS data shape:        {ICRS_raw_data.shape}  (7 features)")
    print(f"  Cartesian data shape:   {Cartesian_raw_data.shape}  (7 features)")
    print(f"  {props_key} shape:  {props_array.shape}  ({len(prop_cols)} columns)")
    print(f"  Labels shape:           {labels.shape}  (label_col={label_col}, log={log_label})")


# ===========================================================================
# prog_mass: random progenitors in the Milky Way, target log10 stellar mass
# ===========================================================================

def setup_prog_mass_globals():
    """Sets astropy's Galactocentric frame defaults to v4.0 and builds the cosmology and the Milky Way potential.

    Returns (cosmo, mw): colossus's planck18 cosmology and gala's BovyMWPotential2014.
    """
    _ = coord.galactocentric_frame_defaults.set("v4.0")
    cosmo = cosmology.setCosmology("planck18", persistence="")
    mw = gp.BovyMWPotential2014(units=galactic)
    return cosmo, mw


class ProgenitorParams:
    """Initial conditions, stellar mass and integration times of one stream's progenitor, as astropy quantities.

    `ra`, `dec`, `distance`: the progenitor's ICRS position.
    `pm_ra_cosdec`, `pm_dec`, `radial_velocity`: its ICRS proper motions and line-of-sight velocity.
    `mstar`: its stellar mass.
    `t1`, `t2`, `dt`: the start, end and step of the integration.
    """
    def __init__(
        self,
        ra, dec, distance,
        pm_ra_cosdec, pm_dec, radial_velocity,
        mstar, t1, t2, dt,
    ):
        self.ra = ra
        self.dec = dec
        self.distance = distance
        self.pm_ra_cosdec = pm_ra_cosdec
        self.pm_dec = pm_dec
        self.radial_velocity = radial_velocity
        self.mstar = mstar
        self.t1 = t1
        self.t2 = t2
        self.dt = dt

    def __iter__(self):
        """Iterates over (attribute name, value) pairs, e.g. ('mstar', mstar)."""
        return iter(self.__dict__.items())

    def to_dict(self):
        """The attributes as {name: value}."""
        return {key: value for key, value in self}

    def galactocentric_position(self):
        """The progenitor's Galactocentric phase-space position.

        Returns a gala PhaseSpacePosition, from the ICRS initial conditions transformed to astropy's current Galactocentric frame.
        """
        icrs = coord.ICRS(
            ra=self.ra,
            dec=self.dec,
            distance=self.distance,
            pm_ra_cosdec=self.pm_ra_cosdec,
            pm_dec=self.pm_dec,
            radial_velocity=self.radial_velocity,
        )
        cart = icrs.transform_to(coord.Galactocentric()).cartesian
        return gd.PhaseSpacePosition(cart)


# Stellar-to-halo mass relations, as rows of (log10 Mstar/Msun, log10 M200c/Msun).
SMHM_TABLES = {
    # FIRE Latte/ELVIS fit, Fig. 2(a) of Sales, Wetzel & Fattahi 2022 (https://arxiv.org/abs/2206.05295).
    "FIRE_LatteELVIS": np.array([
        [5.36048,  9.44142],
        [6.47021,  9.67062],
        [6.8652,   9.75211],
        [7.57053,  9.9966],
        [8.3605,  10.57214],
    ]),
}


def SMHM(Mstar_in_Msun, smhm_model: str = "FIRE_LatteELVIS"):
    """Stellar-to-halo mass relation: the halo mass M200c of a given stellar mass.

    Returns M200c in Msun, interpolated linearly in log-log from SMHM_TABLES[smhm_model], and extrapolated linearly outside the table (above log10 Mstar = 8.3605 for the default table).

    `Mstar_in_Msun`: the stellar mass in Msun.
    `smhm_model`: a key of SMHM_TABLES; the default is the FIRE Latte/ELVIS fit.
    """
    table = SMHM_TABLES[smhm_model]
    log_Mstar = table[:, 0]
    log_Mhalo = table[:, 1]
    interp = interp1d(log_Mstar, log_Mhalo, kind="linear", fill_value="extrapolate")
    M200c_in_Msun = 10 ** interp(np.log10(Mstar_in_Msun))
    return M200c_in_Msun


def SSHS(Mhalo_200c_in_Msun, z, cosmo):
    """Stellar-size halo-size relation: the stellar half-light radius of a halo.

    Returns R_e = 0.02 (1 + z)^-0.2 (C_vir / 10)^-0.7 R_vir in kpc, with the Ludlow et al. 2016 concentration converted from the 200c to the virial definition.

    `Mhalo_200c_in_Msun`: the halo mass M200c in Msun.
    `z`: the redshift.
    `cosmo`: the colossus cosmology, for h = H0 / 100, since colossus takes masses in Msun/h and returns radii in kpc/h.
    """
    C_200c = concentration.modelLudlow16(
        Mhalo_200c_in_Msun * (cosmo.H0 / 100), z=z
    )[0]
    M_vir, R_vir, C_vir = mass_defs.changeMassDefinition(
        Mhalo_200c_in_Msun * (cosmo.H0 / 100), C_200c, z, "200c", "vir"
    )
    R_vir_in_kpc = R_vir / (cosmo.H0 / 100)
    Re_in_kpc = 0.02 * (1 + z) ** (-0.2) * (C_vir / 10) ** (-0.7) * R_vir_in_kpc
    return Re_in_kpc


def Re_to_Rscale(Re_in_kpc, profile: str = "hernquist"):
    """Converts a half-light radius to the scale radius of a Plummer or Hernquist profile.

    Returns the scale radius in kpc, R_e sqrt(2^(2/3) - 1) for Plummer and R_e / (1 + sqrt(2)) for Hernquist; raises ValueError for any other profile.

    `Re_in_kpc`: the half-light radius in kpc.
    `profile`: 'plummer' or 'hernquist'.
    """
    if profile == "plummer":
        return Re_in_kpc * math.sqrt(2 ** (2 / 3) - 1)
    elif profile == "hernquist":
        return Re_in_kpc / (1.0 + math.sqrt(2.0))
    else:
        raise ValueError(
            "Unsupported profile type. Choose from 'plummer' or 'hernquist'."
        )


def max_distance(x, y, z):
    """Computes the largest distance between any two of the points.

    Returns that distance, in the unit of the coordinates.

    `x`, `y`, `z`: the points' coordinates.
    """
    coords = np.column_stack([x, y, z])
    return np.max(pdist(coords))


def compute_orbit(progenitor_params: ProgenitorParams, mw, whole_time_space: bool = False):
    """Integrates the progenitor's orbit in the Milky Way potential.

    Returns the gala Orbit, from t1 to t2 if whole_time_space, else from -1.5 Gyr to 0, with step dt.

    `progenitor_params`: the progenitor's ICRS initial conditions and times.
    `mw`: the Milky Way potential.
    `whole_time_space`: integrate over the progenitor's own t1 to t2 instead of the fixed -1.5 Gyr to 0.
    """
    ics = progenitor_params.galactocentric_position()

    if whole_time_space:
        orbit = gp.Hamiltonian(mw).integrate_orbit(
            ics,
            dt=progenitor_params.dt,
            t1=progenitor_params.t1,
            t2=progenitor_params.t2,
        )
    else:
        orbit = gp.Hamiltonian(mw).integrate_orbit(
            ics, dt=progenitor_params.dt, t1=-1.5 * u.Gyr, t2=0 * u.Gyr
        )
    return orbit


def prog_mass_stream_gen(
    progenitor_params: ProgenitorParams,
    stream_id: int,
    orbit,
    mw,
    cosmo,
    smhm_model: str = "FIRE_LatteELVIS",
    star_pot_form: str = "hernquist",
    attempt_seed: int = 0,
):
    """Generates the mock stream of one progenitor in the Milky Way potential.

    Returns (stream_df, prog_df): the per-particle table, and a one-row table of the progenitor (progenitor_type 'DG', stream_id, the orbit's pericenter, apocenter and eccentricity, Criterion_2, and every ProgenitorParams field as progenitor_<name>).

    The progenitor potential is an NFW halo plus a stellar Plummer or Hernquist profile: the halo's M200c comes from SMHM and its concentration from Ludlow et al. 2016 at the redshift of lookback time -t1, and the stellar scale radius from the SSHS half-light radius.
    Criterion_2 is 1 if the stream's largest pairwise particle distance exceeds 120 kpc, else 0.

    `progenitor_params`: the progenitor's initial conditions, stellar mass and times.
    `stream_id`: the id written in both tables.
    `orbit`: the progenitor's orbit from compute_orbit, for its pericenter, apocenter and eccentricity.
    `mw`: the Milky Way potential.
    `cosmo`: the colossus cosmology.
    `smhm_model`: the SMHM table's name (see SMHM).
    `star_pot_form`: the stellar profile, 'hernquist' or 'plummer'.
    `attempt_seed`: seeds the stream's particle release.
    """
    w0 = progenitor_params.galactocentric_position()

    mstar = progenitor_params.mstar
    mhalo_200c = SMHM(mstar.value, smhm_model)
    redshift = cosmo.lookbackTime(-1 * progenitor_params.t1.value, inverse=True)
    R_half = SSHS(mhalo_200c, z=redshift, cosmo=cosmo)

    if star_pot_form == "plummer":
        rscale = Re_to_Rscale(R_half, profile="plummer")
        pot_star = gp.PlummerPotential(m=mstar, b=rscale * u.kpc, units=galactic)
    elif star_pot_form == "hernquist":
        rscale = Re_to_Rscale(R_half, profile="hernquist")
        pot_star = gp.HernquistPotential(m=mstar, c=rscale * u.kpc, units=galactic)
    else:
        raise ValueError(f"Unknown star_pot_form: {star_pot_form}")

    C_200c = concentration.modelLudlow16(
        mhalo_200c * (cosmo.H0 / 100), z=redshift
    )[0]
    pot_DM = gp.NFWPotential.from_M200_c(mhalo_200c * u.Msun, C_200c, units=galactic)
    pot_total = pot_DM + pot_star

    rng = np.random.RandomState(attempt_seed % (2**32))
    df_model = ms.FardalStreamDF(gala_modified=False, random_state=rng)
    gen_stream = ms.MockStreamGenerator(df_model, mw, progenitor_potential=pot_total)
    stream, _ = gen_stream.run(
        w0, mstar,
        t1=progenitor_params.t1,
        t2=progenitor_params.t2,
        dt=progenitor_params.dt,
    )

    stream_df = stream_to_df(stream, stream_id)

    criterion_2 = 1 if max_distance(stream.x, stream.y, stream.z) > 120 else 0

    prog_df = pd.DataFrame({
        "progenitor_type":  ["DG"],
        "stream_id":        [stream_id],
        "analytical_peri":  [orbit.pericenter()],
        "analytical_apo":   [orbit.apocenter()],
        "analytical_ecc":   [orbit.eccentricity()],
        "Criterion_2":      [criterion_2],
    })
    for key, value in progenitor_params:
        prog_df[f"progenitor_{key}"] = [value]

    return stream_df, prog_df


def _reseed(attempt_seed):
    """Reseeds Python's and numpy's global RNGs with the attempt's seed, so the attempt's draws depend only on that seed.

    Returns nothing.

    `attempt_seed`: the attempt's seed, from seed_iter.
    """
    random.seed(attempt_seed)
    np.random.seed(attempt_seed % (2**32))   # numpy seed must be < 2^32


def _try_generate_prog_mass(task):
    """Draws one progenitor and generates its stream, in a worker process.

    Returns (stream_df, prog_df, info_str) for an accepted stream; None to skip it (NaN orbit, pericenter above 100 kpc, Criterion_2 failed, or gala's "Larger nmax is needed" error).

    `task`: (attempt_seed, smhm_model, star_pot_form), from seed_iter.
    """
    attempt_seed, smhm_model, star_pot_form = task
    _reseed(attempt_seed)

    # The gala/astropy objects are rebuilt inside the subprocess.
    cosmo, mw = setup_prog_mass_globals()

    try:
        progenitor_params = ProgenitorParams(
            ra=round(random.uniform(0, 360), 0) * u.degree,
            dec=round(random.uniform(-90, 90), 0) * u.degree,
            distance=round(random.uniform(5, 100), 1) * u.kpc,
            pm_ra_cosdec=round(random.uniform(-5, 5), 1) * u.mas / u.yr,
            pm_dec=round(random.uniform(-5, 5), 1) * u.mas / u.yr,
            radial_velocity=round(random.uniform(-200, 200), 0) * u.km / u.s,
            mstar=round(10 ** random.uniform(6.5, 8.5)) * u.Msun,
            t1=-2.0 * u.Gyr,
            t2= 0.0 * u.Gyr,
            dt= 1.0 * u.Myr,
        )

        orbit = compute_orbit(progenitor_params, mw, whole_time_space=True)

        if any(np.isnan(v) for v in [
            orbit.pericenter(), orbit.apocenter(), orbit.eccentricity()
        ]):
            return None  # NaN orbit: skip

        if orbit.pericenter() > 100 * u.kpc:
            return None  # pericenter too large: skip

        # stream_id is a placeholder; the main process reassigns it.
        stream_df, prog_df = prog_mass_stream_gen(
            progenitor_params,
            stream_id=attempt_seed,   # temporary unique id
            orbit=orbit,
            mw=mw,
            cosmo=cosmo,
            smhm_model=smhm_model,
            star_pot_form=star_pot_form,
            attempt_seed=attempt_seed,
        )

        if prog_df["Criterion_2"].values[0] == 0:
            return None  # Criterion 2 failed: skip

        info = (
            f"  Orbit → peri={orbit.pericenter():.2f}  "
            f"apo={orbit.apocenter():.2f}  "
            f"ecc={orbit.eccentricity():.3f}"
        )
        return stream_df, prog_df, info

    except RuntimeError as e:
        if "Larger nmax is needed" in str(e):
            return None   # known benign error: skip
        raise


# The progenitor property columns saved in the prog_properties dataset, with their units.
PROG_UNITS = {
    "analytical_peri":            "kpc",
    "analytical_apo":             "kpc",
    "analytical_ecc":             "dimensionless",
    "progenitor_ra":              "deg",
    "progenitor_dec":             "deg",
    "progenitor_distance":        "kpc",
    "progenitor_pm_ra_cosdec":    "mas/yr",
    "progenitor_pm_dec":          "mas/yr",
    "progenitor_radial_velocity": "km/s",
    "progenitor_mstar":           "Msun",
    "progenitor_t1":              "Gyr",
    "progenitor_t2":              "Gyr",
    "progenitor_dt":              "Myr",
}


def generate_prog_mass(args):
    """Generates args.num_streams accepted progenitor-mass streams, with num_streams as the base seed.

    Returns nothing; writes args.output through save_dataset.

    `args`: the parsed `prog_mass` command line.
    """
    base_seed = args.num_streams
    random.seed(base_seed)
    np.random.seed(base_seed)

    num_workers = resolve_num_workers(args.num_workers)

    print(f"Random base seed : {base_seed}")
    print(f"Target streams   : {args.num_streams}")
    print(f"Worker processes : {num_workers}")
    print(f"SMHM model       : {args.smhm_model}")
    print(f"Star pot form    : {args.star_pot_form}")
    print()

    tasks = seed_iter(base_seed, args.smhm_model, args.star_pot_form)
    all_streams, all_progs_df = collect_streams(
        _try_generate_prog_mass, tasks, args.num_streams, num_workers
    )

    save_dataset(
        args.output, all_streams, all_progs_df,
        prop_cols=list(PROG_UNITS), prop_units=PROG_UNITS, props_key="prog_properties",
        label_col=args.label_col, log_label=args.log_label,
    )


# ===========================================================================
# subhalo: GD-1-like streams perturbed by a subhalo, target log10 M(<10 pc)
# ===========================================================================
# Every stream shares one fixed encounter geometry, the same progenitor orbit and the same subhalo orbit, with the impact 495 Myr ago (the impact time of the fiducial GD-1 spur-and-gap model of Bonaca et al. 2019, arXiv:1811.03631), so every stream is perturbed.
# Only the subhalo's Hernquist mass M and scale radius r_s vary, log-uniformly in [10^6, 10^7.5] Msun and [1, 10^1.5] pc.
# The target is log10 M(<10 pc), with M(<r) = M r^2 / (r + r_s)^2 for a Hernquist profile; M and r_s are stored alongside it in pert_properties.

# Added to num_streams to form the base seed, so this dataset's seeds never coincide with those of the progenitor-mass dataset of the same size.
SEED_OFFSET = 1_000_000

T_START  = -3.0 * u.Gyr
T_IMPACT = -495 * u.Myr
# 2000 release steps x 2 tails = 4000 particles per stream, the same count as the progenitor-mass dataset.
# gala integrates mock streams with the adaptive DOP853 integrator, so dt sets the release cadence, not the integration accuracy.
DT = 1.5 * u.Myr

PROG_MASS = 2.5e4 * u.Msun
PROG_RS   = 10 * u.pc

LOG_PERT_MASS_RANGE = (6.0, 7.5)   # log10 Msun
LOG_PERT_RS_RANGE   = (0.0, 1.5)   # log10 pc
ENCLOSED_RADIUS_PC  = 10.0


def setup_subhalo_globals():
    """Builds the Milky Way potential and the Galactocentric frame of the subhalo task.

    Returns (ham, gc_frame): the Hamiltonian of a spherical logarithmic potential (v_c = 225 km/s, r_h = 0), and the Galactocentric frame (galcen_distance 8 kpc, z_sun 0) used for the ICRS observables.
    """
    ham = gp.Hamiltonian(gp.LogarithmicPotential(
        v_c=225 * u.km / u.s, r_h=0 * u.kpc, q1=1, q2=1, q3=1, units=galactic
    ))
    gc_frame = coord.Galactocentric(galcen_distance=8 * u.kpc, z_sun=0 * u.pc)
    return ham, gc_frame


def hernquist_enclosed_mass(mass, r_s, r):
    """Computes the mass of a Hernquist sphere within radius r, M r^2 / (r + r_s)^2.

    Returns the enclosed mass, in the unit of `mass`.

    `mass`: the total mass M.
    `r_s`: the scale radius.
    `r`: the radius, in the unit of r_s.
    """
    return mass * r**2 / (r + r_s) ** 2


def subhalo_stream_gen(ham, pert_mass, pert_rs, attempt_seed):
    """Generates the mock stream of the fixed GD-1-like progenitor, perturbed by a Hernquist subhalo.

    Returns the gala mock stream, run from T_START to 0 with release step DT.

    `ham`: the Milky Way Hamiltonian, from setup_subhalo_globals.
    `pert_mass`: the subhalo's total mass in Msun.
    `pert_rs`: the subhalo's scale radius in pc.
    `attempt_seed`: seeds the stream's particle release.
    """
    prog_w0 = gd.PhaseSpacePosition(
        pos=[-19.36473268, -7.23486128, 5.02312534] * u.kpc,
        vel=[0.07986908, -0.12925221, -0.12822027] * u.kpc / u.Myr,
        frame=ham.frame,
    )
    prog_pot = gp.HernquistPotential(PROG_MASS, PROG_RS, units=galactic)

    # The subhalo's phase-space position at impact, integrated back to the start.
    pert_at_impact = gd.PhaseSpacePosition(
        pos=[-18.198455, 2.7829913, 11.173008] * u.kpc,
        vel=[-51.051972, -216.7645, -113.60831] * u.km / u.s,
        frame=ham.frame,
    )
    pert_orbit = ham.integrate_orbit(pert_at_impact, dt=-0.1 * u.Myr, t1=T_IMPACT, t2=T_START)
    pert_pot = gp.HernquistPotential(pert_mass * u.Msun, pert_rs * u.pc, units=galactic)
    nbody = gd.DirectNBody(
        pert_orbit[-1],
        particle_potentials=[pert_pot],
        external_potential=ham.potential,
        frame=ham.frame,
    )

    rng = np.random.RandomState(attempt_seed % (2**32))
    df_model = ms.FardalStreamDF(gala_modified=False, random_state=rng)
    gen_stream = ms.MockStreamGenerator(df_model, ham, progenitor_potential=prog_pot)
    stream, _ = gen_stream.run(
        prog_w0, prog_pot.parameters["m"],
        nbody=nbody, dt=DT, t1=T_START, t2=0 * u.Gyr,
    )
    return stream


def _try_generate_subhalo(task):
    """Draws one subhalo and generates its perturbed stream, in a worker process.

    Returns (stream_df, pert_df, info_str); None to skip the attempt on gala's "Larger nmax is needed" error.

    `task`: (attempt_seed,), from seed_iter.
    """
    (attempt_seed,) = task
    _reseed(attempt_seed)

    # The gala/astropy objects are rebuilt inside the subprocess.
    ham, gc_frame = setup_subhalo_globals()

    pert_mass = 10 ** random.uniform(*LOG_PERT_MASS_RANGE)   # Msun
    pert_rs   = 10 ** random.uniform(*LOG_PERT_RS_RANGE)     # pc
    pert_m10pc = hernquist_enclosed_mass(pert_mass, pert_rs, ENCLOSED_RADIUS_PC)

    try:
        stream = subhalo_stream_gen(ham, pert_mass, pert_rs, attempt_seed)
    except RuntimeError as e:
        if "Larger nmax is needed" in str(e):
            return None   # known benign error: skip
        raise

    # stream_id is a placeholder; the main process reassigns it.
    stream_df = stream_to_df(stream, attempt_seed, galactocentric_frame=gc_frame)
    pert_df = pd.DataFrame({
        "stream_id":  [attempt_seed],
        "pert_mass":  [pert_mass],
        "pert_r_s":   [pert_rs],
        "pert_m10pc": [pert_m10pc],
    })

    info = (
        f"  Subhalo → M={pert_mass:.3e} Msun  r_s={pert_rs:.2f} pc  "
        f"M(<10 pc)={pert_m10pc:.3e} Msun"
    )
    return stream_df, pert_df, info


# The subhalo property columns saved in the pert_properties dataset, with their units.
PERT_UNITS = {
    "pert_mass":  "Msun",
    "pert_r_s":   "pc",
    "pert_m10pc": "Msun",
}


def generate_subhalo(args):
    """Generates args.num_streams subhalo streams, with num_streams + SEED_OFFSET as the base seed.

    Returns nothing; writes args.output through save_dataset.

    `args`: the parsed `subhalo` command line.
    """
    base_seed = args.num_streams + SEED_OFFSET
    num_workers = resolve_num_workers(args.num_workers)

    print(f"Random base seed : {base_seed}")
    print(f"Target streams   : {args.num_streams}")
    print(f"Worker processes : {num_workers}")
    print(f"Release step dt  : {DT}")
    print()

    all_streams, all_perts_df = collect_streams(
        _try_generate_subhalo, seed_iter(base_seed), args.num_streams, num_workers
    )

    save_dataset(
        args.output, all_streams, all_perts_df,
        prop_cols=list(PERT_UNITS), prop_units=PERT_UNITS, props_key="pert_properties",
        label_col=args.label_col, log_label=args.log_label,
    )


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _add_common_args(parser, seed_help, output_default, label_default, label_help, label_choices=None):
    """Adds the flags that both subcommands share.

    Returns nothing.

    `parser`: the subcommand's parser.
    `seed_help`: the help text of --num_streams, which says how the base seed is formed.
    `output_default`: the default of --output.
    `label_default`, `label_help`, `label_choices`: the default, help text and choices of --label_col.
    """
    parser.add_argument("--num_streams", type=int, default=1000, help=seed_help)
    parser.add_argument(
        "--output", type=str, default=output_default,
        help="Output HDF5 file path for the processed feature dataset.",
    )
    parser.add_argument(
        "--num_workers", type=int, default=None,
        help=(
            "Number of parallel worker processes. "
            "Defaults to $SLURM_CPUS_PER_TASK if set, else os.cpu_count()."
        ),
    )
    parser.add_argument("--label_col", type=str, default=label_default, choices=label_choices, help=label_help)
    parser.add_argument(
        "--log_label", action=argparse.BooleanOptionalAction, default=True,
        help="Apply log10 to the label value. Use --no-log_label to disable.",
    )


def parse_args(argv=None):
    """Parses the command line.

    Returns the argparse Namespace, with `func` set to the subcommand's generate function.

    `argv`: the argument list, or None for sys.argv.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "prog_mass", help="progenitor-mass streams",
        description="Generate synthetic stellar stream datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_common_args(
        p,
        seed_help="Number of streams to generate. num_streams itself is used as the base seed.",
        output_default="prog_mass_reg_dataset.h5",
        label_default="progenitor_mstar",
        label_help=(
            "Column from prog_properties to use as the label (pid). "
            "Must be one of the numeric columns stored in prog_properties."
        ),
    )
    p.add_argument(
        "--smhm_model", type=str, default="FIRE_LatteELVIS",
        choices=sorted(SMHM_TABLES),
        help="Stellar-to-halo mass relation, a key of SMHM_TABLES.",
    )
    p.add_argument(
        "--star_pot_form", type=str, default="hernquist",
        choices=["hernquist", "plummer"],
        help="Stellar potential profile for the progenitor.",
    )
    p.set_defaults(func=generate_prog_mass)

    p = sub.add_parser(
        "subhalo", help="subhalo-perturbed GD-1-like streams",
        description="Generate subhalo-perturbed GD-1-like stream datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_common_args(
        p,
        seed_help=f"Number of streams to generate. num_streams + {SEED_OFFSET} is used as the base seed.",
        output_default="subhalo_reg_dataset.h5",
        label_default="pert_m10pc",
        label_help="Column from pert_properties to use as the label (pid).",
        label_choices=list(PERT_UNITS),
    )
    p.set_defaults(func=generate_subhalo)

    return parser.parse_args(argv)


def main():
    """Runs the subcommand named on the command line.

    Returns nothing.
    """
    args = parse_args()
    args.func(args)


# The guard is required: spawned workers import this file again.
if __name__ == "__main__":
    main()
