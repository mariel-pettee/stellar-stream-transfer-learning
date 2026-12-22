r"""Draws every figure of the project: the paper figures, the stream figures and the diagnostic plots of training and evaluation.

- Paper figures: Figure 1 (generate_scatter_plot), Figure 2 (generate_cosmo_plot) and the residual figures (generate_residual_plot), which results.py build_table draws, and the proxy gallery (the `gallery` subcommand).
- Stream figures (the `streams` subcommand): the mass-eigenvalue scaling relations and a single-stream figure for presentations.
- Diagnostic plots: the loss curves and prediction plots that training (model.py) and evaluation (evaluate.py) write next to each run.

Importing this module sets no global style, and it needs neither torch nor LaTeX.
Each paper and stream figure applies the paper style (use_paper_style) when it is drawn, which needs LaTeX on PATH; the diagnostic plots keep the default matplotlib look.

    python src/plotting.py gallery --input_raw data/raw/streams/prog_mass_reg_dataset_10000.h5
    python src/plotting.py streams --input_raw data/raw/streams/prog_mass_reg_dataset_10000.h5 --plot_scaling
    python src/plotting.py datasets    # figures/fig{1,2}_datasets{_raw,}.png: example #1 of each dataset, before and after preprocessing
"""
import argparse
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.container import ErrorbarContainer
from matplotlib.legend_handler import HandlerErrorbar
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)

from data import (
    sample_bounded_ball,
    sample_bounded_ellipsoid,
    sample_box,
    sample_cube,
    sample_gaussian_ball,
    sample_gaussian_ellipsoid,
)
from utils import REPO_ROOT, pca_axes, random_rotation, sqrt_eigenvalues


# ---------------------------------------------------------------------------
# Paper style
# ---------------------------------------------------------------------------

# LaTeX text in Computer Modern, the serif of the paper body.
# Needs LaTeX on PATH: run `module load texlive/2024` after activating the conda env, or conda takes PATH priority.
PAPER_RC = {
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
}


def use_paper_style(whitegrid=False):
    """Applies the paper style to every figure drawn after it, as a global rcParams change.

    Returns nothing.

    `whitegrid`: first apply seaborn's whitegrid theme, as Figure 1 and the residual figures do.
    """
    if whitegrid:
        import seaborn as sns
        sns.set_theme(style="whitegrid")
    plt.rcParams.update(PAPER_RC)


# ---------------------------------------------------------------------------
# Figure 1: test R^2 per model and dataset size
# ---------------------------------------------------------------------------

# The main figure draws OmniLearned scratch as a grey band, not in its category color, so every figure draws it in the grey of the band's mean line.
SCRATCH_LINE_GREY = '0.3'


def _seed_counts(df):
    """Seeds per size for the x tick labels, e.g. {'prog_mass_3d_x_y_z_40': 10, ...}, the most any model has at that size."""
    return {ds: int(df.loc[df['Dataset'] == ds, 'n_indices'].max()) for ds in df['Dataset'].unique()}


def generate_scatter_plot(df, save_plot_path, r2_reference_var, styles, scratch_ref, model_label, dataset_label,
                          r2_ymin=0.0, columns=None):
    """Draws the main figure, the test R^2 of each model at each dataset size, as PNG and PDF, in the paper style with seaborn's whitegrid theme.

    Returns nothing.

    `df`: plot rows (from results.summarize_model and results.select_sweep_lr), one per model and size, with MSEs; not empty.
    `save_plot_path`: the PNG path; the PDF goes next to it under the same name.
    `r2_reference_var`: Var(y_test), to turn MSE into R^2.
    `styles`: [(model, marker, color), ...] for every Model_Name of df, in legend order, from results.build_model_styles.
    `scratch_ref`: the Model_Name drawn as the scratch band instead of as points, or None.
    `model_label`: a function from Model_Name to legend label (results.pretty_model_name).
    `dataset_label`: a function from dataset key to tick label (results.pretty_dataset_label).
    `r2_ymin`: the bottom of the y-axis.
    `columns`: the dataset keys of the x-axis columns, in order; None takes the sizes that df has. A column without rows stays empty, so a partial figure keeps the full figure's layout.
    """
    use_paper_style(whitegrid=True)
    y_col, error_col, stat_col = "Mean Test MSE", "Std Test MSE", "Stat Std Test MSE"
    has_nested_error = stat_col in df.columns

    df = df.copy()
    if has_nested_error:
        # A single-run model (eigenvalue_regression, a deterministic fit) has no stat_col value, because its whole error bar is the bootstrap std.
        # Its band therefore takes the error bar, instead of being an invisible NaN.
        df[stat_col] = df[stat_col].fillna(df[error_col])
    # R^2 = 1 - MSE / Var(y_test) is affine in MSE, so the mean and the stds convert directly, without redoing the per-run aggregation.
    df[y_col] = 1.0 - df[y_col] / r2_reference_var
    df[error_col] = df[error_col] / r2_reference_var
    if has_nested_error:
        df[stat_col] = df[stat_col] / r2_reference_var
    # A model below R^2 = 0, worse than predicting the test mean, is drawn at 0 without error bar or band, so the y-axis can start at 0.
    # The table keeps its real value, and the paper's caption says how these points are drawn.
    df['Below Zero'] = df[y_col] < 0
    df.loc[df['Below Zero'], [y_col, error_col] + ([stat_col] if has_nested_error else [])] = 0.0

    # The paper includes the figure at \textwidth (5.5 in), so every font size below prints at about 0.46x its value.
    # The height leaves room for the legend in the empty lower part of the axes.
    plt.figure(figsize=(12, 8))
    ax = plt.gca()

    datasets = list(columns) if columns is not None else list(df['Dataset'].unique())
    x_mapping = {ds: i for i, ds in enumerate(datasets)}

    # Same marker within a category and a color per model; drawing in category order sets the legend order.
    legend_rank = {m: i for i, (m, _, _) in enumerate(styles)}

    # Each dataset size owns 1.0 of x-space; the points spread over 0.7 of it, leaving a 0.15 gap on each side.
    dodge_width = 0.7
    # Within each size the points go by R^2, highest on the left, so each cluster reads as a ranking; ties keep the legend order.
    offsets = {}
    for ds in datasets:
        ds_rows = df[(df['Dataset'] == ds) & (df['Model_Name'] != scratch_ref)]
        ranked = sorted(zip(ds_rows['Model_Name'], ds_rows[y_col]),
                        key=lambda mr: (-mr[1], legend_rank[mr[0]]))
        slots = np.linspace(-dodge_width / 2, dodge_width / 2, len(ranked)) if len(ranked) > 1 else [0]
        for (model, _), slot in zip(ranked, slots):
            offsets[(model, ds)] = slot
    # Fixed width of the shaded bootstrap band, about the spacing between neighbouring points (dodge_width / (points per size - 1)).
    band_width = 0.05
    # Greys of the scratch band, shared with the legend: outer band = total uncertainty, inner band = bootstrap std, line = mean.
    total_grey, stat_grey, line_grey = '0.85', '0.68', SCRATCH_LINE_GREY

    # One errorbar per drawn model, in legend order, for the legend.
    model_handles = []

    for model, marker, color in styles:
        model_data = df[df['Model_Name'] == model]
        if model_data.empty or model == scratch_ref:
            continue

        x_vals, y_vals, y_errs, y_stats = [], [], [], []
        # x of the points below R^2 = 0, drawn at 0 without error bar or band.
        below_zero_x = []

        for _, row in model_data.iterrows():
            x = x_mapping[row['Dataset']] + offsets[(model, row['Dataset'])]
            if row['Below Zero']:
                below_zero_x.append(x)
                continue
            x_vals.append(x)
            y_vals.append(row[y_col])
            y_errs.append(row[error_col])
            if has_nested_error:
                y_stats.append(row[stat_col])

        if has_nested_error:
            # The bootstrap part as a translucent band rather than a second error bar, which reads better and stays visible when short.
            # Drawn at a lower zorder, so the marker and the outer bar sit on top.
            for xv, yv, sv in zip(x_vals, y_vals, y_stats):
                ax.add_patch(Rectangle(
                    (xv - band_width / 2, yv - sv),
                    band_width, 2 * sv,
                    facecolor=color,
                    edgecolor='none',
                    alpha=0.35,
                    zorder=3,
                ))

        marker_style = dict(marker=marker, color=color, markersize=8, markeredgecolor='black',
                            markeredgewidth=0.6, linestyle='none', alpha=0.85, zorder=4)
        model_handles.append(plt.errorbar(
            x_vals, y_vals, yerr=y_errs,
            label=model_label(model),
            capsize=5,
            elinewidth=1.5,
            **marker_style,
        ))
        if below_zero_x:
            # clip_on off, so the whole marker shows on the bottom edge rather than only its upper half.
            plt.plot(below_zero_x, [0.0] * len(below_zero_x), clip_on=False, **marker_style)

    if scratch_ref is not None:
        # The scratch band spans its whole size region: the mean as a line, the total uncertainty as the outer band and the bootstrap std as the inner one.
        for _, row in df[df['Model_Name'] == scratch_ref].iterrows():
            i = x_mapping[row['Dataset']]
            span = [i - 0.5, i + 0.5]
            y = row[y_col]
            ax.fill_between(span, y - row[error_col], y + row[error_col], color=total_grey, linewidth=0, zorder=1)
            if has_nested_error:
                ax.fill_between(span, y - row[stat_col], y + row[stat_col], color=stat_grey, linewidth=0, zorder=1)
            ax.hlines(y, *span, colors=line_grey, linewidth=1.5, zorder=2)

    # Each size's tick also gives its number of seeds, the most any model has at that size; an empty column says it has no runs.
    seeds = _seed_counts(df)
    def _seed_label(d):
        if d not in seeds:
            return "(no runs)"
        return f"({seeds[d]} seed{'s' if seeds[d] > 1 else ''})"
    plt.xticks(range(len(datasets)),
               [f"N = {dataset_label(d)}\n{_seed_label(d)}" for d in datasets],
               fontsize=19, fontweight='bold')
    ax.tick_params(axis='y', labelsize=18)

    # The dataset sizes are categories, drawn evenly spaced although their ratios differ.
    # So the x-axis must not look like a number line: no vertical gridlines (they would run through each cluster) and no tick marks, but a boundary line between sizes and alternating shading.
    # Horizontal gridlines stay, since the y-values are read against them.
    ax.xaxis.grid(False)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.5, len(datasets) - 0.5)
    for i in range(len(datasets)):
        if i % 2 == 0:
            ax.axvspan(i - 0.5, i + 0.5, color='0.5', alpha=0.06,
                       linewidth=0, zorder=0)
        if i < len(datasets) - 1:
            ax.axvline(i + 0.5, color='0.75', linewidth=1.0, zorder=0)

    plt.xlabel("Fine-Tuning dataset size", fontsize=22, fontweight='bold')
    plt.ylabel("Test R²", fontsize=22, fontweight='bold')
    # R^2 cannot exceed 1, so the axis ends there.
    plt.ylim(bottom=r2_ymin, top=1.0)

    # One legend inside the axes, in the empty lower part of the three largest sizes.
    # Its bottom sits just above the markers drawn at R^2 = 0, and its top below the baselines at N = 180.
    # It lists the scratch band, every drawn model and the two uncertainties, which the paper's caption defines.
    handles, labels = [], []
    if scratch_ref is not None:
        handles.append((Rectangle((0, 0), 1, 1, facecolor=total_grey, edgecolor='none'),
                        Line2D([], [], color=line_grey, linewidth=1.5)))
        labels.append(model_label(scratch_ref))
    handles += model_handles
    labels += [h.get_label() for h in model_handles]
    # Built by hand: an errorbar of empty data has no caps, and the legend copies only the caps it finds.
    grey = '0.45'
    cap = Line2D([], [], marker='_', markersize=6, markeredgewidth=1.2, color=grey)
    error_key = ErrorbarContainer(
        (Line2D([], [], marker='o', linestyle='none', markersize=4, color=grey,
                markeredgecolor='black', markeredgewidth=0.5),
         (cap, cap),
         (LineCollection([], colors=grey, linewidths=1.2),)),
        has_yerr=True)
    handles.append(error_key)
    labels.append("Total uncertainty")
    if has_nested_error:
        handles.append(Rectangle((0, 0), 1, 1, facecolor=stat_grey, edgecolor='none'))
        labels.append("Stat. uncertainty (bootstrap)")
    ax.legend(handles=handles, labels=labels, loc='lower right', bbox_to_anchor=(0.997, 0.04), borderaxespad=0,
              ncol=3, fontsize=16, framealpha=0.9, labelspacing=0.25, columnspacing=0.6, handlelength=1.3, handletextpad=0.5, borderpad=0.3,
              # A legend errorbar is drawn about a marker high by default, so the bar would hide behind the marker; a longer bar shows it.
              handler_map={error_key: HandlerErrorbar(yerr_size=0.7)})

    plt.tight_layout()
    plt.savefig(save_plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved scatter plot -> {save_plot_path}")
    pdf_plot_path = os.path.splitext(save_plot_path)[0] + '.pdf'
    plt.savefig(pdf_plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved scatter plot -> {pdf_plot_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Figure 2 (Omega_m) and Figure 7 (sigma_8): test R^2 on CosmoBench, one panel per dataset
# ---------------------------------------------------------------------------

def generate_cosmo_plot(panels, save_plot_path, styles, scratch_ref, model_label, ylabel):
    """Draws Figure 2 (Omega_m) or Figure 7 (sigma_8): one panel per CosmoBench dataset, with the test R^2 of each model at each fine-tuning size, as PNG and PDF.

    Returns nothing.

    `panels`: [(title, columns, rows), ...], top to bottom. `columns` is [(N, n_seeds or None), ...] in x order; a column with
    None has no runs and stays empty. `rows` is a list of dicts with keys N, model, r2, total, stat (R^2 units).
    `save_plot_path`: the PNG path; the PDF goes next to it under the same name.
    `styles`: [(model, marker, color), ...] in legend order.
    `scratch_ref`: the model drawn as the scratch band instead of as points.
    `model_label`: a function from model to legend label.
    `ylabel`: the y-axis label, e.g. r"$\Omega_m$ R$^2$".
    """
    use_paper_style(whitegrid=True)
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 4.6 * len(panels)), squeeze=False)
    legend_rank = {m: i for i, (m, _, _) in enumerate(styles)}
    style_of = {m: (marker, color) for m, marker, color in styles}
    total_grey, stat_grey, line_grey = '0.85', '0.68', SCRATCH_LINE_GREY
    dodge_width, band_width = 0.7, 0.05
    drawn = {}  # model -> legend handle
    present = set()  # every model drawn, also those drawn only below R^2 = 0

    for ax, (title, columns, rows) in zip(axes[:, 0], panels):
        x_of = {n: i for i, (n, _) in enumerate(columns)}
        for i, (n, _) in enumerate(columns):
            col = [r for r in rows if r['N'] == n]
            points = sorted((r for r in col if r['model'] != scratch_ref),
                            key=lambda r: (-r['r2'], legend_rank[r['model']]))
            slots = np.linspace(-dodge_width / 2, dodge_width / 2, len(points)) if len(points) > 1 else [0]
            for r, slot in zip(points, slots):
                marker, color = style_of[r['model']]
                x = i + slot
                present.add(r['model'])
                kw = dict(marker=marker, color=color, markersize=8, markeredgecolor='black',
                          markeredgewidth=0.6, linestyle='none', alpha=0.85, zorder=4)
                # As in Figure 1: a model below R^2 = 0 is drawn at 0 without error bar or band.
                if r['r2'] < 0:
                    ax.plot([x], [0.0], clip_on=False, **kw)
                    continue
                ax.add_patch(Rectangle((x - band_width / 2, r['r2'] - r['stat']), band_width, 2 * r['stat'],
                                       facecolor=color, edgecolor='none', alpha=0.35, zorder=3))
                h = ax.errorbar([x], [r['r2']], yerr=[r['total']], capsize=5, elinewidth=1.5,
                                label=model_label(r['model']), **kw)
                drawn.setdefault(r['model'], h)
            for r in col:
                if r['model'] == scratch_ref:
                    span = [i - 0.5, i + 0.5]
                    ax.fill_between(span, r['r2'] - r['total'], r['r2'] + r['total'], color=total_grey, linewidth=0, zorder=1)
                    ax.fill_between(span, r['r2'] - r['stat'], r['r2'] + r['stat'], color=stat_grey, linewidth=0, zorder=1)
                    ax.hlines(r['r2'], *span, colors=line_grey, linewidth=1.5, zorder=2)

        def _tick(n, seeds):
            return f"N = {n}\n" + ("(no runs)" if seeds is None else f"({seeds} seed{'s' if seeds > 1 else ''})")
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels([_tick(n, s) for n, s in columns], fontsize=17)
        ax.tick_params(axis='y', labelsize=16)
        ax.xaxis.grid(False)
        ax.tick_params(axis='x', length=0)
        ax.set_xlim(-0.5, len(columns) - 0.5)
        for i in range(len(columns)):
            if i % 2 == 0:
                ax.axvspan(i - 0.5, i + 0.5, color='0.5', alpha=0.06, linewidth=0, zorder=0)
            if i < len(columns) - 1:
                ax.axvline(i + 0.5, color='0.75', linewidth=1.0, zorder=0)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(title, fontsize=20)
        ax.set_ylabel(ylabel, fontsize=20)
    axes[-1, 0].set_xlabel("Fine-Tuning dataset size", fontsize=20)

    # One legend, in the bottom panel, in the empty space of the two empty columns.
    handles = [(Rectangle((0, 0), 1, 1, facecolor=total_grey, edgecolor='none'),
                Line2D([], [], color=line_grey, linewidth=1.5))]
    labels = [model_label(scratch_ref) + " (mean $\\pm$ total uncert.)"]
    for m, marker, color in styles:
        if m in drawn:
            handles.append(drawn[m])
        elif m in present:
            # Every point of this model is below R^2 = 0, so it has no error bar to reuse: a marker-only handle.
            handles.append(Line2D([], [], marker=marker, color=color, markersize=8, markeredgecolor='black',
                                  markeredgewidth=0.6, linestyle='none', alpha=0.85))
        else:
            continue
        labels.append(model_label(m))
    grey = '0.45'
    cap = Line2D([], [], marker='_', markersize=6, markeredgewidth=1.2, color=grey)
    error_key = ErrorbarContainer(
        (Line2D([], [], marker='o', linestyle='none', markersize=4, color=grey, markeredgecolor='black', markeredgewidth=0.5),
         (cap, cap), (LineCollection([], colors=grey, linewidths=1.2),)), has_yerr=True)
    handles += [error_key, Rectangle((0, 0), 1, 1, facecolor=stat_grey, edgecolor='none')]
    labels += ["Total uncertainty", "Stat. uncertainty (bootstrap)"]
    axes[-1, 0].legend(handles=handles, labels=labels, loc='lower right', bbox_to_anchor=(0.997, 0.03), borderaxespad=0,
                       ncol=2, fontsize=13, framealpha=0.9, labelspacing=0.2, columnspacing=0.6, handlelength=1.3,
                       handletextpad=0.5, borderpad=0.3, handler_map={error_key: HandlerErrorbar(yerr_size=0.7)})

    fig.tight_layout()
    fig.savefig(save_plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved Figure 2 -> {save_plot_path}")
    pdf_plot_path = os.path.splitext(save_plot_path)[0] + '.pdf'
    fig.savefig(pdf_plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved Figure 2 -> {pdf_plot_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Residual figures: residual against true mass
# ---------------------------------------------------------------------------

def _binned_percentiles(x, values, edges, percentiles=(16, 50, 84)):
    """Percentiles of values in each bin of x, as an array of shape (len(percentiles), n_bins); the last bin includes its right edge."""
    bins = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, len(edges) - 2)
    return np.array([np.percentile(values[bins == b], percentiles) for b in range(len(edges) - 1)]).T


# The two residuals generate_residual_plot can draw, from the log residual d = y_pred - y_true: (values from d, y-axis label).
# The target y is log10 of the stellar mass, so the relative error of the mass itself is (M_pred - M_true) / M_true = 10^d - 1, in percent here.
# It is asymmetric, bounded below by -100% and unbounded above, so a symmetric error in d looks larger above 0 than below.
# The log residual d itself, in dex, is the quantity the MSE is computed on, and is symmetric.
_RESIDUAL_QUANTITIES = {
    'relative': (lambda d: 100 * (10 ** d - 1), r"$(M_{\rm pred} - M_{\rm true}) / M_{\rm true}$ [\%]"),
    'log':      (lambda d: d, r"$\log_{10} M_{\rm pred} - \log_{10} M_{\rm true}$ [dex]"),
}


def generate_residual_plot(panels, save_plot_path, quantity='relative', n_bins=9):
    """Draws a residual of a few models on the shared test set against the true mass, one panel per dataset size, as PNG and PDF, in the paper style with seaborn's whitegrid theme.

    Returns nothing.

    Each panel pools every seed's prediction of every test stream and bins them by true mass, in n_bins equal-width bins over the test set's range.
    Per model it draws the median residual as a line and its 16th to 84th percentiles as a band.
    Both quantities are monotonic in y_pred - y_true, so the medians of the two figures are the same streams, transformed.

    `panels`: [(title, [(label, color, marker, prediction, truth), ...]), ...], top to bottom, models in legend order; marker None draws the line alone.
    `save_plot_path`: the PNG path; the PDF goes next to it under the same name.
    `quantity`: 'relative' for the relative mass error in percent, 'log' for the log residual in dex (see _RESIDUAL_QUANTITIES).
    `n_bins`: the number of mass bins.
    """
    use_paper_style(whitegrid=True)
    transform, ylabel = _RESIDUAL_QUANTITIES[quantity]
    # Every model is scored on the same test set, so one set of edges serves every panel.
    all_truth = np.concatenate([truth for _, models in panels for *_, truth in models])
    edges = np.linspace(all_truth.min(), all_truth.max(), n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2

    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 3.6 * len(panels)), sharex=True, sharey=True, squeeze=False)
    for ax, (title, models) in zip(axes[:, 0], panels):
        ax.axhline(0.0, color='0.4', linestyle='--', linewidth=1.0, zorder=1)
        for label, color, marker, prediction, truth in models:
            p16, p50, p84 = _binned_percentiles(truth, transform(prediction - truth), edges)
            ax.fill_between(centers, p16, p84, color=color, alpha=0.2, linewidth=0, zorder=2)
            ax.plot(centers, p50, color=color, linewidth=2, zorder=3, label=label,
                    **({} if marker is None else dict(marker=marker, markersize=6,
                                                      markeredgecolor='black', markeredgewidth=0.5)))
        ax.set_title(title, fontsize=15)
        ax.set_ylabel(ylabel, fontsize=15)
        ax.tick_params(labelsize=13)
    axes[-1, 0].set_xlabel(r"$\log_{10}(M_{\rm true} / M_\odot)$", fontsize=15)
    # One legend in a row above the panels, since the wide bands leave no empty corner inside them.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=len(labels), fontsize=13,
               frameon=False)

    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(save_plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved residual plot -> {save_plot_path}")
    pdf_plot_path = os.path.splitext(save_plot_path)[0] + '.pdf'
    plt.savefig(pdf_plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved residual plot -> {pdf_plot_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Proxy gallery (`gallery`)
# ---------------------------------------------------------------------------

GALLERY_DESCRIPTION = """Draws the paper's proxy gallery: the six synthetic pretraining shapes and one real stream, each with its regression target marked.

The synthetic shapes are sampled afresh here with the samplers of data.py; the stream comes from --input_raw.
In every panel only the target is labelled, in the accent color; in the anisotropic shapes and the stream the other two axes are muted, for shape context only.

Output (under --output_dir, as PNG and PDF): gallery_combined.png, 2 rows (isotropic, anisotropic) x 3 synthetic columns, plus a 4th column with one stream drawn with its PCA target and with its progenitor-mass target.
"""

VIEW_INIT = dict(elev=20, azim=45)
# matplotlib is pinned <3.11 (pyproject.toml), because 3.11's axes3d.depthshade_minalpha multiplies into this alpha and washes the point clouds out.
POINT_KW = dict(s=1, c='steelblue', alpha=0.2, edgecolors='none', zorder=1)
ACCENT = 'crimson'
WIREFRAME_COLOR = '#555555'  # neutral dark gray, does not clash with the colored axis arrows
# In the anisotropic and eigen panels the target axis (dim 0) is drawn in ACCENT and the other two in this gray, as shape context that is not part of the target.
MUTED_AXIS_COLOR = '#999999'
TARGET_AXIS_COLORS = (ACCENT, MUTED_AXIS_COLOR, MUTED_AXIS_COLOR)
LABEL_BBOX = dict(facecolor='white', alpha=0.0, edgecolor='none', pad=1.2)
# Draw ellipsoids at 2-sigma so they stay visible even when one axis is tiny.
ELLIPSOID_K = 2.0


def _rotate(points, rng, rotated):
    """Applies a random rotation (utils.random_rotation, drawn from rng after the points), as training does, or none.

    Returns (points, R): the rotated points and the rotation (the identity if not rotated).

    `points`: the (n, 3) unrotated points.
    `rng`: a numpy Generator.
    `rotated`: draw and apply the rotation.
    """
    R = random_rotation(rng) if rotated else np.eye(3)
    return points @ R.T, R


def box_edges(semi_edges, R):
    """Gives the 12 edges of the box [-a, a] x [-b, b] x [-c, c], rotated by R.

    Returns a list of (start, end) vertex pairs.

    `semi_edges`: (a, b, c), the half edge lengths.
    `R`: the 3x3 rotation.
    """
    signs = np.array([(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    verts = (signs * np.array(semi_edges)) @ R.T
    edges = []
    for i in range(8):
        for j in range(i + 1, 8):
            if int(np.sum(signs[i] != signs[j])) == 1:
                edges.append((verts[i], verts[j]))
    return edges


def _draw_edges(ax, edges):
    """Draws wireframe edges, as from box_edges, in gray."""
    for p1, p2 in edges:
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
                color='dimgray', lw=0.8, alpha=0.7)


def ellipsoid_surface(sigmas, R, scale=1.0, n_u=24, n_v=16):
    """Gives a grid of points on an ellipsoid surface, for plot_wireframe.

    Returns (X, Y, Z), each an (n_u, n_v) array.

    `sigmas`: the three semi-axes, before `scale`.
    `R`: the 3x3 rotation.
    `scale`: multiplier on the sigmas (ELLIPSOID_K draws the 2-sigma surface).
    `n_u`, `n_v`: the number of grid points in azimuth and in polar angle.
    """
    u = np.linspace(0, 2 * np.pi, n_u)
    v = np.linspace(0, np.pi, n_v)
    sx, sy, sz = (s * scale for s in sigmas)
    x = sx * np.outer(np.cos(u), np.sin(v))
    y = sy * np.outer(np.sin(u), np.sin(v))
    z = sz * np.outer(np.ones_like(u), np.cos(v))
    pts = np.stack([x, y, z], axis=-1)  # (n_u, n_v, 3)
    pts_rot = pts @ R.T
    return pts_rot[..., 0], pts_rot[..., 1], pts_rot[..., 2]


def _draw_wireframe(ax, sigmas, R, scale):
    """Draws the ellipsoid surface of ellipsoid_surface(sigmas, R, scale) as a light wireframe."""
    X, Y, Z = ellipsoid_surface(sigmas, R, scale=scale)
    ax.plot_wireframe(X, Y, Z, color=WIREFRAME_COLOR, alpha=0.28, linewidth=0.6)


def set_equal_aspect(ax, points, padding=1.15, half_extent=None):
    """Gives a 3D axes the same range on all three axes, so shapes are not distorted.

    Returns nothing.

    `ax`: the 3D axes.
    `points`: the points; the range is centred on their bounding box.
    `padding`: multiplier on half the points' largest extent, used when half_extent is None.
    `half_extent`: a fixed half-width, e.g. shared by all panels of a figure so their sizes compare; None fits the points.
    """
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    centers = (mins + maxs) / 2
    if half_extent is None:
        half_extent = (maxs - mins).max() / 2 * padding
    ax.set_xlim(centers[0] - half_extent, centers[0] + half_extent)
    ax.set_ylim(centers[1] - half_extent, centers[1] + half_extent)
    ax.set_zlim(centers[2] - half_extent, centers[2] + half_extent)
    ax.set_box_aspect((1, 1, 1))


def _finish_panel(ax, points, **aspect_kw):
    """Sets the equal-aspect box (set_equal_aspect with aspect_kw), the view angle and no ticks."""
    set_equal_aspect(ax, points, **aspect_kw)
    ax.view_init(**VIEW_INIT)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


def draw_cube_length_arrow(ax, a, R, color=ACCENT):
    """Draws a double-headed arrow labelled a along one cube edge, just outside the cube.

    Returns nothing.

    `ax`: the 3D axes.
    `a`, `R`: the cube's edge length and rotation.
    `color`: the color of the arrow and its label.
    """
    h = a / 2
    # Along the unrotated +x edge, shifted in unrotated -z so it sits below the cube and is not mistaken for a wireframe edge.
    z_off = a * 0.06
    p_start = R @ np.array([-h, -h, -h - z_off])
    p_end   = R @ np.array([ h, -h, -h - z_off])
    mid = (p_start + p_end) / 2
    half = (p_end - p_start) / 2

    # Two single-headed quivers from the midpoint, in opposite directions.
    ax.quiver(*mid, *half,
              color=color, arrow_length_ratio=0.18, linewidth=2)
    ax.quiver(*mid, *(-half),
              color=color, arrow_length_ratio=0.18, linewidth=2)

    # Straight down in world coordinates, not in the cube's own frame, so the label lands below the arrow on screen whatever the rotation.
    # At VIEW_INIT's 20 degree elevation, world down is close to screen down, while a shift in the cube's frame can point along the line of sight and leave the label on the arrow.
    # va='top' hangs the label below that point; the default baseline alignment would grow it upward, back onto the arrow.
    text_off = np.array([0, 0, -a * 0.15])
    ax.text(*(mid + text_off), '$a$',
            color=color, fontsize=11, ha='center', va='top', fontweight='bold',
            bbox=LABEL_BBOX)


def draw_principal_axes(ax, sigmas, R, names, colors, scale=1.0, label_pad=1.5):
    """Draws the three half-axes as arrows from the origin, each labelled near its tip.

    Returns nothing.

    `ax`: the 3D axes.
    `sigmas`: the three half-axis lengths, before `scale`; an axis with sigma <= 0 is skipped.
    `R`: the rotation of the shape.
    `names`: three LaTeX labels; an empty string draws the arrow without a label.
    `colors`: three colors.
    `scale`: multiplier on the sigmas, matching the ellipsoid surface's scale.
    `label_pad`: puts each label at this multiple of its arrow's shaft vector; one float for all axes, or a tuple of three.
    """
    pads = (label_pad, label_pad, label_pad) if np.isscalar(label_pad) else label_pad
    for i, (sigma, name, color, pad) in enumerate(zip(sigmas, names, colors, pads)):
        if sigma <= 0:
            continue
        axis_local = np.zeros(3)
        axis_local[i] = sigma * scale
        v = R @ axis_local          # shaft endpoint = parameter value
        shaft_len = np.linalg.norm(v)
        # Fixed absolute arrowhead length, so all three axes look the same.
        head_abs = max(sigmas) * scale * 0.12   # 12% of longest axis
        head_ratio = head_abs / (shaft_len + head_abs) if shaft_len > 0 else 0.18
        vq = v + v / shaft_len * head_abs if shaft_len > 0 else v
        ax.quiver(0, 0, 0, vq[0], vq[1], vq[2],
                  color=color, arrow_length_ratio=head_ratio, linewidth=1.2, zorder=10)
        tip = v * pad
        ax.text(*tip, name, color=color, fontsize=10, ha='center',
                fontweight='bold', bbox=LABEL_BBOX, zorder=10)


def _draw_radius_arrow(ax, length, label, color=ACCENT, axis_dir=np.array([1.0, 0.0, 0.0]),
                       text_pad=1.25):
    """Labelled arrow from the origin along axis_dir whose shaft is `length` long, with the head beyond it."""
    v = axis_dir * length           # shaft endpoint = parameter value
    head_ratio = 0.12
    vq = v / (1 - head_ratio)      # total quiver so shaft = length
    ax.quiver(0, 0, 0, vq[0], vq[1], vq[2],
              color=color, arrow_length_ratio=head_ratio, linewidth=2, zorder=10)
    ax.text(*(v * text_pad), label, color=color, fontsize=10, ha='center',
            fontweight='bold', bbox=LABEL_BBOX, zorder=10)


def render_cube_sample(ax, a, n_particles, rng, rotated=False, half_extent=None):
    """Draws one cube sample with its wireframe edges and edge-length arrow.

    Returns nothing.

    `ax`: the 3D axes.
    `a`: the edge length.
    `n_particles`, `rng`: passed to data.sample_cube.
    `rotated`: apply a random rotation, as training does.
    `half_extent`: the panel's fixed half-width (see set_equal_aspect); None fits the points.
    """
    points, R = _rotate(sample_cube(a, n_particles, rng), rng, rotated)
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], **POINT_KW)
    _draw_edges(ax, box_edges((a / 2, a / 2, a / 2), R))
    draw_cube_length_arrow(ax, a, R)
    _finish_panel(ax, points, half_extent=half_extent)


def render_ellipsoid_sample(ax, sigmas, n_particles, rng, rotated=False, half_extent=None):
    """Draws one Gaussian-ellipsoid sample with its 2-sigma wireframe and half-axes.

    The cloud is genuinely 3D and anisotropic, but only sigma_x (dim 0) is the gaussian_ellipsoid target, so the sigma_y and sigma_z axes are muted.

    Returns nothing.

    `ax`: the 3D axes.
    `sigmas`: (sigma_x, sigma_y, sigma_z).
    `n_particles`, `rng`: passed to data.sample_gaussian_ellipsoid.
    `rotated`: as in render_cube_sample.
    `half_extent`: the panel's fixed half-width; None uses 1.2 x the 2-sigma longest axis.
    """
    points, R = _rotate(sample_gaussian_ellipsoid(sigmas, n_particles, rng), rng, rotated)
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], **POINT_KW)
    _draw_wireframe(ax, sigmas, R, ELLIPSOID_K)
    # The in-plot labels carry names only, so they do not pile up at the origin.
    # Only sigma_x, the target, is accented; sigma_y and sigma_z are muted.
    draw_principal_axes(ax, sigmas, R,
                        names=(r'$2\sigma_x$', r'$2\sigma_y$', r'$2\sigma_z$'),
                        colors=TARGET_AXIS_COLORS, scale=ELLIPSOID_K,
                        label_pad=(1.4, 3.5, 2.0))
    # The box is sized from the 2-sigma longest axis, not from the points, whose long Gaussian tails would blow it up and shrink the wireframe to a dot.
    if half_extent is None:
        half_extent = max(sigmas) * ELLIPSOID_K * 1.2
    _finish_panel(ax, points, half_extent=half_extent)


def render_ball_sample(ax, r, n_particles, rng, half_extent=None):
    """Draws one bounded-ball sample with its boundary sphere and radius arrow.

    Returns nothing.

    `ax`: the 3D axes.
    `r`: the radius.
    `n_particles`, `rng`: passed to data.sample_bounded_ball.
    `half_extent`: the panel's fixed half-width; None uses 1.2 r.
    """
    points = sample_bounded_ball(r, n_particles, rng)
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], **POINT_KW)
    # Wireframe sphere at radius r (ellipsoid_surface with equal sigmas).
    _draw_wireframe(ax, (r, r, r), np.eye(3), 1.0)
    _draw_radius_arrow(ax, r, '$r$', text_pad=2.0)
    if half_extent is None:
        half_extent = r * 1.2
    _finish_panel(ax, points, half_extent=half_extent)


def render_gaussian_ball_sample(ax, sigma, n_particles, rng, half_extent=None):
    """Draws one Gaussian-ball sample with its 2-sigma sphere and radius arrow.

    Returns nothing.

    `ax`: the 3D axes.
    `sigma`: the std on every axis.
    `n_particles`, `rng`: passed to data.sample_gaussian_ball.
    `half_extent`: the panel's fixed half-width; None uses 1.4 x the 2-sigma radius.
    """
    points = sample_gaussian_ball(sigma, n_particles, rng)
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], **POINT_KW)
    # Wireframe sphere at 2-sigma, comparable to the ellipsoid panels.
    _draw_wireframe(ax, (sigma, sigma, sigma), np.eye(3), ELLIPSOID_K)
    _draw_radius_arrow(ax, sigma * ELLIPSOID_K, r'$2\sigma$', text_pad=2.0)
    if half_extent is None:
        half_extent = sigma * ELLIPSOID_K * 1.4
    _finish_panel(ax, points, half_extent=half_extent)


def render_hard_ellipsoid_sample(ax, semi_axes, n_particles, rng, rotated=False, half_extent=None):
    """Draws one bounded-ellipsoid sample with its boundary wireframe and semi-axes.

    The cloud is genuinely 3D and anisotropic, but only a (dim 0, the longest semi-axis) is the bounded_ellipsoid target, so the b and c axes are muted.

    Returns nothing.

    `ax`: the 3D axes.
    `semi_axes`: (a, b, c).
    `n_particles`, `rng`: passed to data.sample_bounded_ellipsoid.
    `rotated`: as in render_cube_sample.
    `half_extent`: the panel's fixed half-width; None uses 1.2 x the longest semi-axis.
    """
    points, R = _rotate(sample_bounded_ellipsoid(semi_axes, n_particles, rng), rng, rotated)
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], **POINT_KW)
    # Wireframe at the boundary itself (scale=1.0), since the points fill the ellipsoid uniformly up to it.
    _draw_wireframe(ax, semi_axes, R, 1.0)
    draw_principal_axes(ax, semi_axes, R,
                        names=(r'$a$', r'$b$', r'$c$'),
                        colors=TARGET_AXIS_COLORS, scale=1.0,
                        label_pad=(1.5, 2.0, 2.5))
    if half_extent is None:
        half_extent = max(semi_axes) * 1.2
    _finish_panel(ax, points, half_extent=half_extent)


def render_box_sample(ax, semi_edges, n_particles, rng, rotated=False, half_extent=None):
    """Draws one box sample with its wireframe edges and semi-edges.

    The cloud is genuinely 3D and anisotropic, but only a (dim 0, the longest semi-edge) is the box target, so the b and c axes are muted.

    Returns nothing.

    `ax`: the 3D axes.
    `semi_edges`: (a, b, c), the half edge lengths.
    `n_particles`, `rng`: passed to data.sample_box.
    `rotated`: as in render_cube_sample.
    `half_extent`: the panel's fixed half-width; None uses 1.2 x the longest semi-edge.
    """
    points, R = _rotate(sample_box(semi_edges, n_particles, rng), rng, rotated)
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], **POINT_KW)
    _draw_edges(ax, box_edges(semi_edges, R))
    draw_principal_axes(ax, semi_edges, R,
                        names=(r'$a$', r'$b$', r'$c$'),
                        colors=TARGET_AXIS_COLORS, scale=1.0,
                        label_pad=(1.5, 2.0, 2.5))
    if half_extent is None:
        half_extent = max(semi_edges) * 1.2
    _finish_panel(ax, points, half_extent=half_extent)


def render_eigen_sample(ax, points):
    """Draws one real stream, centred, with its PCA 2-sigma ellipsoid and principal axes.

    PCA gives three eigenvalues, but only lambda1 (the largest, dim 0, since utils.pca_axes sorts descending) is the eigen proxy's target, so the lambda2 and lambda3 axes are muted.

    Returns nothing.

    `ax`: the 3D axes.
    `points`: the stream's (n, 3) raw coordinates, in kpc.
    """
    sigmas, R, center = pca_axes(points)
    pts_c = points - center
    ax.scatter(pts_c[:, 0], pts_c[:, 1], pts_c[:, 2], **POINT_KW)
    _draw_wireframe(ax, sigmas, R, ELLIPSOID_K)
    # Only the target axis is labelled: the lambda2 and lambda3 arrows stay, to show the shape, but without text.
    # label_pad is a multiple of the arrow vector, so on those two short arrows both labels landed near the origin and overlapped.
    draw_principal_axes(
        ax, sigmas, R,
        names=(r'$2\sqrt{\lambda_1}$', '', ''),
        colors=TARGET_AXIS_COLORS, scale=ELLIPSOID_K,
        label_pad=(1.5, 4.0, 3.0),
    )
    # Real streams are curved and non-Gaussian and can reach beyond the 2-sigma ellipsoid, so the box is fitted to the points to keep the whole stream visible.
    _finish_panel(ax, pts_c, padding=1.05)


def render_target_stream(ax, points):
    """Draws one real stream, centred, as the downstream task sees it: the point cloud alone, in the same box as render_eigen_sample.

    Its target, the progenitor mass, is not a length, so there is no arrow to draw; the caller labels it in text.

    Returns nothing.

    `ax`: the 3D axes.
    `points`: the stream's (n, 3) raw coordinates, in kpc.
    """
    pts_c = points - points.mean(axis=0)
    ax.scatter(pts_c[:, 0], pts_c[:, 1], pts_c[:, 2], **POINT_KW)
    _finish_panel(ax, pts_c, padding=1.05)


def make_combined_gallery(output_path, input_raw, stream_idx=0, num_particles=4000, seed=0, rotated=True):
    r"""Draws the combined publication figure in the paper style: the six synthetic proxies in 2 rows (isotropic, anisotropic) x 3 columns, and one real stream in a 4th column.

    Only the isotropic/anisotropic split is labelled, because it is the one with a clear performance difference.
    Each column pairs shape-analogous proxies, so the boundary type (sharp, smooth, soft) is still visible from column to column, just not annotated.
    The 4th column shows the same stream twice: with its PCA target, as the Real-Stream PCA pretraining sees it, and with its progenitor-mass target, as the downstream task sees it.
    Only the target differs between the two, which is exactly how the PCA pretraining data are made.

    Layout:
        row 0 (Isotropic / 1D target): Cube, Bounded Ball, Gaussian Ball, Real-Stream PCA
        row 1 (Anisotropic / 1D target): Box, Bounded Ellipsoid, Gaussian Ellipsoid, Target Stream

    The paper includes the figure at \textwidth (5.5 in), so with the 12 in canvas every font prints at about 0.46x its size, as in the main result figure.
    The titles and row labels match that figure's tick labels, and the in-panel labels its legend.

    Returns nothing; writes output_path and a PDF of the same name next to it.

    `output_path`: the PNG path.
    `input_raw`: the raw HDF5 with Cartesian_data and pid (the log10 progenitor mass), for the stream column.
    `stream_idx`: the stream's index in input_raw.
    `num_particles`: the points per synthetic sample.
    `seed`: the seed of the sampling rng.
    `rotated`: rotate the cube and the anisotropic shapes randomly, as training does.
    """
    use_paper_style()
    rng = np.random.default_rng(seed)
    with h5py.File(input_raw, 'r') as f:
        stream_points = np.asarray(f['Cartesian_data'][stream_idx, :, 0:3])
        stream_log_mass = float(f['pid'][stream_idx, 0])

    # One curated sample per proxy (chosen to fill ~50-85% of the unified panel).
    CUBE_A        = 10.0
    BOX_EDGES     = (10.0, 5.0, 2.0)
    BALL_R        = 5.0
    HELL_AXES     = (10.0, 5.0, 2.0)
    GBALL_SIGMA   = 5.0    # 2σ wireframe ≈ 10
    GELL_SIGMAS   = (10.0, 5.0, 2.0)  # 2σ: 20/10/4, within the training range
    HALF_EXTENT   = 22.0   # shared bounding-box half-width of every synthetic panel, in the proxies' unitless coordinates

    TITLE_FS = 19   # panel titles and row labels, as the main result figure's tick labels
    LABEL_FS = 16   # labels inside the panels, as the main result figure's legend
    # Enlarges each 3D box inside its axes, so the panels sit closer together; the data range of each box is unchanged.
    BOX_ZOOM = 1.18
    PANEL_NAMES = {
        'cube':               'Cube',
        'box':                'Box',
        'bounded_ball':       'Bounded Ball',
        'bounded_ellipsoid':  'Bounded Ellipsoid',
        'gaussian_ball':      'Gaussian Ball',
        'gaussian_ellipsoid': 'Gaussian Ellipsoid',
        'stream_pca':         'Real-Stream PCA',
        'stream_target':      'Target Stream',
    }
    # All six proxies are 1-target: in the isotropic row the target sets the whole shape, in the anisotropic row it is one of three axes and the other two are muted.
    # The row labels describe the synthetic columns only; the stream column is set apart by a line.
    ROW_LABELS  = ['1D target\nIsotropic', '1D target\nAnisotropic']
    GRID = [('cube',  'bounded_ball',          'gaussian_ball',             'stream_pca'),
            ('box', 'bounded_ellipsoid',   'gaussian_ellipsoid', 'stream_target')]

    fig = plt.figure(figsize=(12, 6.4))
    # A narrow empty column before the stream column holds the separating line, and room for labels that reach past the last synthetic panel.
    gs  = fig.add_gridspec(2, 5, width_ratios=(1, 1, 1, 0.12, 1), hspace=0.12, wspace=0.0,
                           left=0.12, right=0.995, top=0.93, bottom=0.01)

    axes = [[fig.add_subplot(gs[r, c], projection='3d')
             for c in (0, 1, 2, 4)] for r in range(2)]

    render_fns = {
        'cube':          lambda ax: render_cube_sample(
                             ax, CUBE_A, num_particles, rng,
                             rotated=rotated, half_extent=HALF_EXTENT),
        'box':         lambda ax: render_box_sample(
                             ax, BOX_EDGES, num_particles, rng,
                             rotated=rotated, half_extent=HALF_EXTENT),
        'bounded_ball':  lambda ax: render_ball_sample(
                             ax, BALL_R, num_particles, rng,
                             half_extent=HALF_EXTENT),
        'bounded_ellipsoid': lambda ax: render_hard_ellipsoid_sample(
                             ax, HELL_AXES, num_particles, rng,
                             rotated=rotated, half_extent=HALF_EXTENT),
        'gaussian_ball': lambda ax: render_gaussian_ball_sample(
                             ax, GBALL_SIGMA, num_particles, rng,
                             half_extent=HALF_EXTENT),
        'gaussian_ellipsoid': lambda ax: render_ellipsoid_sample(
                             ax, GELL_SIGMAS, num_particles, rng,
                             rotated=rotated, half_extent=HALF_EXTENT),
        'stream_pca':    lambda ax: render_eigen_sample(ax, stream_points),
        'stream_target': lambda ax: render_target_stream(ax, stream_points),
    }
    for row, row_types in enumerate(GRID):
        for col, ptype in enumerate(row_types):
            ax = axes[row][col]
            render_fns[ptype](ax)
            ax.set_title(PANEL_NAMES[ptype], fontsize=TITLE_FS, fontweight='bold', pad=0)
            # In every panel the target is the accent-colored label and the muted labels name the other axes.
            # At this font size the muted labels pile up on each other, so only the target is labelled, as render_eigen_sample already does; the muted arrows stay, for the shape.
            # The render functions draw the labels small, so they are raised here.
            for text in list(ax.texts):
                if text.get_color() == MUTED_AXIS_COLOR:
                    text.remove()
                else:
                    text.set_fontsize(LABEL_FS)
            ax.set_box_aspect((1, 1, 1), zoom=BOX_ZOOM)
            # A transparent background, so a label reaching past its panel is not hidden under the next one.
            ax.patch.set_visible(False)

    # The progenitor mass is not a length, so the target stream has no arrow; its target is written in the accent color instead, with its value, since the stream is real data with units.
    axes[1][3].text2D(0.5, 0.97, rf'$\log_{{10}}(M_\star / M_\odot) = {stream_log_mass:.2f}$',
                      transform=axes[1][3].transAxes, ha='center', va='top', fontsize=LABEL_FS, color=ACCENT)

    # Row labels, in the left margin.
    for row, label in enumerate(ROW_LABELS):
        ax_pos = axes[row][0].get_position()
        fig.text(ax_pos.x0 - 0.005, ax_pos.y0 + ax_pos.height / 2,
                 label, ha='right', va='center',
                 fontsize=TITLE_FS, fontweight='bold', multialignment='center')

    # A line sets the real-stream column apart from the synthetic ones.
    x_sep = (axes[0][2].get_position().x1 + axes[0][3].get_position().x0) / 2
    fig.add_artist(plt.Line2D([x_sep, x_sep], [0.03, 0.97], color='0.6', linewidth=1.2))

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    pdf_output_path = os.path.splitext(output_path)[0] + '.pdf'
    plt.savefig(pdf_output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {output_path}, {pdf_output_path}')


def run_gallery(args):
    """Draws gallery_combined into --output_dir.

    Returns nothing.

    `args`: the parsed `gallery` command line.
    """
    os.makedirs(args.output_dir, exist_ok=True)
    make_combined_gallery(
        output_path=os.path.join(args.output_dir, 'gallery_combined.png'),
        input_raw=args.input_raw,
        num_particles=args.num_particles,
        seed=args.seed,
        rotated=args.rotated,
    )


# ---------------------------------------------------------------------------
# Stream figures (`streams`)
# ---------------------------------------------------------------------------

STREAMS_DESCRIPTION = "Stream visualizations: mass-eigenvalue scaling relations and a presentation-quality single-stream figure."


def plot_scaling_relations(args, f):
    """Scatters each stream's PCA scales sqrt(lambda_j) against its log progenitor mass, one panel per j, each with a least-squares line, in the paper style.

    Returns nothing; writes args.output_scaling and a PDF of the same name next to it, and raises KeyError if args.mass_key is not in the file.

    `args`: the parsed command line (uses mass_key and output_scaling).
    `f`: the open raw HDF5 file.
    """
    from scipy import stats

    use_paper_style()
    if args.mass_key not in f:
        raise KeyError(f"Key '{args.mass_key}' not found. Available: {list(f.keys())}")

    masses = f[args.mass_key][:]

    print("Extracting eigenvalues for all streams...")
    all_sigmas = sqrt_eigenvalues(f['Cartesian_data'], progress=True)

    print(f"Plotting scaling relations to {args.output_scaling}...")
    # The paper includes this at \columnwidth (397.5pt = 5.5in), so the 18in-wide figure is scaled to ~0.31x and a default 10pt label would land at about 3pt.
    # The font sizes below are therefore chosen in source units to come out at roughly 6-9pt once scaled.
    # Changing figsize means rescaling all of them.
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
    TITLE_FS, LABEL_FS, TICK_FS, LEGEND_FS = 30, 26, 22, 20

    titles = [r'$\sqrt{\lambda_1}$', r'$\sqrt{\lambda_2}$', r'$\sqrt{\lambda_3}$']
    ylabels = [r'$\sqrt{\lambda_1}\ \mathrm{[kpc]}$',
               r'$\sqrt{\lambda_2}\ \mathrm{[kpc]}$',
               r'$\sqrt{\lambda_3}\ \mathrm{[kpc]}$']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    for j in range(3):
        ax = axes[j]
        ax.scatter(masses, all_sigmas[:, j], s=5, alpha=0.3, c=colors[j], edgecolors='none')

        # Least-squares line, with its slope and R^2 in the legend.
        m_flat = masses.flatten()
        s_flat = all_sigmas[:, j].flatten()
        slope, intercept, r_value, _, _ = stats.linregress(m_flat, s_flat)
        x_fit = np.linspace(m_flat.min(), m_flat.max(), 200)
        y_fit = slope * x_fit + intercept
        ax.plot(x_fit, y_fit, color='k', linewidth=1.5, linestyle='--',
                label=f'slope={slope:.2f}, $R^2$={r_value**2:.2f}')
        ax.legend(fontsize=LEGEND_FS, loc='upper left')

        ax.set_xlabel(r'$\log_{10}(M_\star / M_\odot)$', fontsize=LABEL_FS)
        ax.set_ylabel(ylabels[j], fontsize=LABEL_FS)
        ax.set_title(titles[j], fontsize=TITLE_FS)
        ax.tick_params(axis='both', labelsize=TICK_FS)
        ax.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.savefig(args.output_scaling, dpi=300)
    pdf_output_scaling = os.path.splitext(args.output_scaling)[0] + '.pdf'
    plt.savefig(pdf_output_scaling, dpi=300)
    print(f"Saved scaling plot -> {args.output_scaling}, {pdf_output_scaling}")
    print("Done!")


def _mw_potential_slice(potential, axis_i, axis_j, pts, n=300):
    """MW potential on an n x n grid over axes (axis_i, axis_j), reaching 30% of the points' range past them on each side, at the third axis's median; returns (gi, gj, values)."""
    import astropy.units as u
    all_axes = [0, 1, 2]
    axis_k = [a for a in all_axes if a not in (axis_i, axis_j)][0]

    i_min, i_max = pts[:, axis_i].min(), pts[:, axis_i].max()
    j_min, j_max = pts[:, axis_j].min(), pts[:, axis_j].max()
    pad_i = (i_max - i_min) * 0.3
    pad_j = (j_max - j_min) * 0.3
    gi = np.linspace(i_min - pad_i, i_max + pad_i, n)
    gj = np.linspace(j_min - pad_j, j_max + pad_j, n)
    GI, GJ = np.meshgrid(gi, gj)
    GK = np.full_like(GI, np.median(pts[:, axis_k]))

    coords = np.zeros((3, n * n))
    coords[axis_i] = GI.ravel()
    coords[axis_j] = GJ.ravel()
    coords[axis_k] = GK.ravel()

    q = coords * u.kpc
    pot_vals = potential.energy(q).value.reshape(n, n)
    return gi, gj, pot_vals


def plot_stream_beauty(args, f):
    """Draws one stream for presentations, in the paper style: dark background, particles colored along the first principal axis, no axes.

    Returns nothing; writes args.output_stream_beauty (default stream_beauty_idx<N>.png).

    `args`: the parsed command line (uses the beauty_* options).
    `f`: the open raw HDF5 file.
    """
    use_paper_style()
    if args.output_stream_beauty is None:
        args.output_stream_beauty = f"stream_beauty_idx{args.beauty_stream_idx}.png"
    pts = f['Cartesian_data'][args.beauty_stream_idx, :, 0:3].astype(float)

    # Centre the stream, unless the potential is drawn, which needs the real galactocentric coordinates.
    if not args.beauty_mw_potential:
        pts = pts - pts.mean(axis=0)

    # Color by the projection onto the first principal component, the stream's long axis.
    cov = np.cov(pts.T)
    _, vecs = np.linalg.eigh(cov)
    pc1 = vecs[:, -1]
    proj = pts @ pc1
    c = (proj - proj.min()) / (proj.max() - proj.min())

    # The --beauty_planes choices as axis-index pairs.
    plane_map = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}
    requested = args.beauty_planes
    if 'all' in requested:
        requested = ['xy', 'xz', 'yz']
    pairs = [plane_map[p] for p in requested]

    n_panels = len(pairs)
    fig_w = 5 * n_panels
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, 5), facecolor='black')
    if n_panels == 1:
        axes = [axes]

    potential = None
    if args.beauty_mw_potential:
        import gala.potential as gp
        potential = gp.MilkyWayPotential()

    for ax, (i, j) in zip(axes, pairs):
        ax.set_facecolor('black')

        if potential is not None:
            gi, gj, pot_vals = _mw_potential_slice(potential, i, j, pts)
            ax.imshow(pot_vals, origin='lower',
                      extent=[gi[0], gi[-1], gj[0], gj[-1]],
                      cmap='magma', alpha=0.4, aspect='auto',
                      vmin=np.percentile(pot_vals, 5),
                      vmax=np.percentile(pot_vals, 95))

        ax.scatter(pts[:, i], pts[:, j], c=c, cmap=args.beauty_cmap,
                   s=0.8, alpha=0.5, linewidths=0, rasterized=True)
        ax.set_aspect('equal')
        ax.axis('off')

    plt.subplots_adjust(wspace=0.02, left=0.01, right=0.99, top=0.99, bottom=0.01)
    plt.savefig(args.output_stream_beauty, dpi=300, bbox_inches='tight', facecolor='black')
    plt.close(fig)
    print(f"Saved {args.output_stream_beauty}")


def run_streams(args):
    """Makes the stream figures requested on the command line from --input_raw.

    Returns nothing; exits if neither --plot_scaling nor --plot_stream_beauty is passed.

    `args`: the parsed `streams` command line.
    """
    if not (args.plot_scaling or args.plot_stream_beauty):
        raise SystemExit("Nothing to do: pass --plot_scaling and/or --plot_stream_beauty.")

    with h5py.File(args.input_raw, 'r') as f:
        if args.plot_scaling:
            plot_scaling_relations(args, f)
        if args.plot_stream_beauty:
            plot_stream_beauty(args, f)


# ---------------------------------------------------------------------------
# Diagnostic plots of training and evaluation (default matplotlib style)
# ---------------------------------------------------------------------------

# One color per target, for the OmniLearned diagnostic plots (up to 6 targets).
TARGET_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']


def plot_pred_vs_true_worst(targets, preds, ids, epoch_num, savefig_path):
    """Scatters predicted against true targets around the y = x line, with the 10 worst predictions (by absolute error) marked and labelled by stream ID.

    Returns nothing; saves the figure to savefig_path and prints the worst IDs.

    `targets`, `preds`: the true and predicted targets.
    `ids`: the stream IDs, in the same order.
    `epoch_num`: the epoch shown in the title.
    `savefig_path`: the image path.
    """
    targets = np.array(targets)
    preds = np.array(preds)
    ids = np.array(ids)

    plt.figure(figsize=(10, 10))

    plt.scatter(targets, preds, color='blue', alpha=0.3, s=30, label='Data Points')

    errors = np.abs(targets - preds)

    top_k = 10
    if len(errors) < top_k:
        top_k = len(errors)

    worst_indices = np.argsort(errors)[-top_k:]

    bad_targets = targets[worst_indices]
    bad_preds = preds[worst_indices]
    bad_ids = ids[worst_indices]

    plt.scatter(bad_targets, bad_preds, color='red', s=100, edgecolors='black', zorder=5, label=f'Worst {top_k} Predictions')

    for t, p, sid in zip(bad_targets, bad_preds, bad_ids):
        plt.annotate(f'ID: {sid}',
                     xy=(t, p),
                     xytext=(5, 5),
                     textcoords='offset points',
                     fontsize=9,
                     color='darkred',
                     fontweight='bold')

    data_min = min(np.min(targets), np.min(preds))
    data_max = max(np.max(targets), np.max(preds))
    buffer = (data_max - data_min) * 0.05
    plot_min = data_min - buffer
    plot_max = data_max + buffer

    plt.plot([plot_min, plot_max], [plot_min, plot_max], 'r--', lw=2, label='Perfect Prediction (y=x)')

    plt.title(f'Predictions vs. True Values (Epoch {epoch_num})', fontsize=16)
    plt.xlabel('True Values (Targets)', fontsize=14)
    plt.ylabel('Predicted Values', fontsize=14)

    plt.gca().set_aspect('equal', adjustable='box')
    plt.xlim(plot_min, plot_max)
    plt.ylim(plot_min, plot_max)

    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(savefig_path, dpi=300)
    print("bad id list:", bad_ids)


def _finish_deepsets_loss_curve(last_epoch, out_path):
    """Sets the axis labels, legend, log y-axis and right margin shared by the two DeepSets loss curves, then saves the figure."""
    plt.xlabel('Epochs', fontsize=14)
    plt.ylabel('MSE Loss (Log Scale)', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3, which="both")
    plt.yscale('log')

    plt.xlim(right=last_epoch * 1.15)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)


def plot_deepsets_loss_curve(train_losses, val_losses):
    """Plots the DeepSets train and val loss per epoch on a log y-axis, with the final values annotated.

    Returns nothing; saves loss_curve.png in the current directory.

    `train_losses`, `val_losses`: one loss per epoch.
    """
    plt.figure(figsize=(10, 6))

    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, label='Train Loss', color='blue', linewidth=2)
    plt.plot(epochs, val_losses, label='Val Loss', color='orange', linewidth=2, linestyle='--')

    final_train = train_losses[-1]
    final_val = val_losses[-1]
    last_epoch = len(train_losses)

    plt.annotate(f'{final_train:.4f}',
                 xy=(last_epoch, final_train),
                 xytext=(10, 0), textcoords='offset points',
                 color='blue', fontweight='bold')
    plt.annotate(f'{final_val:.4f}',
                 xy=(last_epoch, final_val),
                 xytext=(10, 0), textcoords='offset points',
                 color='orange', fontweight='bold')

    plt.title(f'Loss Over Epochs (Final Val: {final_val:.4f})', fontsize=16)
    _finish_deepsets_loss_curve(last_epoch, 'loss_curve.png')


def plot_deepsets_test_loss_curve(test_losses):
    """Plots the DeepSets test loss per epoch on a log y-axis, with the final value annotated.

    Returns nothing; saves loss_curve_test.png in the current directory.

    `test_losses`: one loss per epoch.
    """
    plt.figure(figsize=(10, 6))

    epochs = range(1, len(test_losses) + 1)
    plt.plot(epochs, test_losses, label='Test Loss', color='green', linewidth=2)

    final_test = test_losses[-1]
    last_epoch = len(test_losses)

    plt.annotate(f'Final: {final_test:.4f}',
                 xy=(last_epoch, final_test),
                 xytext=(10, 0), textcoords='offset points',
                 color='green', fontweight='bold')

    plt.title('Test Loss Performance', fontsize=16)
    _finish_deepsets_loss_curve(last_epoch, 'loss_curve_test.png')


def plot_loss_curve(train_losses, val_losses, best_epoch_num, overall_test_metric, out_path):
    """Plots train and val loss vs epoch, with the best-val epoch and its test MSE marked.

    Returns nothing; saves the figure to out_path.

    `train_losses`, `val_losses`: the per-epoch losses.
    `best_epoch_num`: the best-val epoch (1-based), or None.
    `overall_test_metric`: the test MSE at that epoch, or None/NaN to leave it out.
    `out_path`: the PNG path.
    """
    epochs = np.arange(1, len(train_losses) + 1)
    test_label = "Test MSE"

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label='Train Loss', color=TARGET_COLORS[0], linewidth=2)
    plt.plot(epochs, val_losses, label='Validation Loss', color=TARGET_COLORS[1], linewidth=2)

    if best_epoch_num is not None:
        plt.axvline(x=best_epoch_num, color='gray', linestyle='--', alpha=0.6, label=f'Best Val Epoch ({best_epoch_num})')
        if overall_test_metric is not None and not np.isnan(overall_test_metric):
            plt.plot(best_epoch_num, overall_test_metric, marker='*', markersize=15,
                     color='#d62728', markeredgecolor='black', label=f'{test_label} ({overall_test_metric:.4f})')
            plt.annotate(f'{test_label}: {overall_test_metric:.4f}',
                         xy=(best_epoch_num, overall_test_metric),
                         xytext=(best_epoch_num + (len(epochs)*0.02), overall_test_metric),
                         fontsize=11, fontweight='bold', color='#d62728',
                         arrowprops=dict(arrowstyle='->', color='#d62728'))

    plt.title('Training/Validation Loss Curve & Best Epoch Test Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.legend(loc='best', fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_true_vs_pred_combined(t_matrix, p_matrix, epoch_num, mse_val, out_path):
    """Scatter-plots predicted vs true values of every target, with the y = x line.

    Returns nothing; saves the figure to out_path.

    `t_matrix`, `p_matrix`: true and predicted values, of shape (n_samples, n_targets).
    `epoch_num`: the best-val epoch, shown in the title.
    `mse_val`: the test MSE, shown in the title.
    `out_path`: the PNG path.
    """
    plt.figure(figsize=(10, 6))

    min_val = min(np.min(t_matrix), np.min(p_matrix))
    max_val = max(np.max(t_matrix), np.max(p_matrix))

    n_vars = t_matrix.shape[1]
    for i in range(n_vars):
        c = TARGET_COLORS[i % len(TARGET_COLORS)]
        plt.scatter(t_matrix[:, i], p_matrix[:, i], color=c, alpha=0.6, edgecolors='white', s=30, label=f'Var {i+1}')

    plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', linewidth=2.5, label='Perfect Prediction (y=x)')

    plt.title(f'Predicted vs. True Values | All Variables | Best Epoch {epoch_num} (Overall MSE: {mse_val:.4f})', fontsize=13, fontweight='bold')
    plt.xlabel('True Values (Targets)', fontsize=11)
    plt.ylabel('Predicted Values', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='best')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_ratio_combined(t_matrix, p_matrix, epoch_num, mse_val, out_path):
    """Plots the predicted/true ratio vs the true value for every target, skipping samples whose true value is 0.

    Returns nothing; saves the figure to out_path.

    The y-range follows the 1st to 99th percentile of the ratios.

    `t_matrix`, `p_matrix`: true and predicted values, of shape (n_samples, n_targets).
    `epoch_num`: the best-val epoch, shown in the title.
    `mse_val`: the test MSE, shown in the title.
    `out_path`: the PNG path.
    """
    plt.figure(figsize=(10, 6))
    all_ratios = []

    n_vars = t_matrix.shape[1]
    for i in range(n_vars):
        t = t_matrix[:, i]
        p = p_matrix[:, i]
        mask = t != 0
        safe_t = t[mask]
        safe_p = p[mask]
        if len(safe_t) > 0:
            ratios = safe_p / safe_t
            all_ratios.extend(ratios)
            c = TARGET_COLORS[i % len(TARGET_COLORS)]
            plt.scatter(safe_t, ratios, color=c, alpha=0.6, edgecolors='white', s=30, label=f'Var {i+1}')

    plt.axhline(y=1.0, color='red', linestyle='--', linewidth=2.5, label='Perfect Prediction (Ratio=1)')
    plt.title(f'Ratio (Pred/True) vs. True | All Variables | Best Epoch {epoch_num} (Overall MSE: {mse_val:.4f})', fontsize=13, fontweight='bold')
    plt.xlabel('True Values (Targets)', fontsize=11)
    plt.ylabel('Ratio (Predicted / True)', fontsize=11)

    if all_ratios:
        y_min, y_max = np.percentile(all_ratios, [1, 99])
        plt.ylim(max(0, y_min - 0.2), y_max + 0.2)

    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='best')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_r2_curve(val_r2_ptt, best_epoch_num, out_path, refs=None):
    """Plots the validation R^2 of each target vs epoch.

    Returns nothing; saves the figure to out_path.

    The y-range is clipped to [-0.2, 1.05] so the 0-1 band is legible; early epochs far below 0 run off the bottom, and the title says so.

    `val_r2_ptt`: R^2 per epoch and target, of shape (n_epochs, n_targets).
    `best_epoch_num`: the best-val epoch, drawn as a vertical line, or None.
    `out_path`: the PNG path.
    `refs`: optional [(label, [v0, v1, ...])]; each label draws one horizontal line per target, in that target's color and a line style of its own, so a curve pairs with its reference value.
    """
    epochs = np.arange(1, val_r2_ptt.shape[0] + 1)
    n_targets = val_r2_ptt.shape[1]

    plt.figure(figsize=(10, 6))
    for i in range(n_targets):
        c = TARGET_COLORS[i % len(TARGET_COLORS)]
        plt.plot(epochs, val_r2_ptt[:, i], color=c, linewidth=2, label=f'Val R² target_{i}')

    if refs:
        ref_linestyles = ['--', ':', '-.']
        for r_idx, (label, values) in enumerate(refs):
            ls = ref_linestyles[r_idx % len(ref_linestyles)]
            for t, v in enumerate(values):
                if t >= n_targets:
                    break
                c = TARGET_COLORS[t % len(TARGET_COLORS)]
                plt.axhline(y=v, color=c, linestyle=ls, alpha=0.7, linewidth=1.5,
                            label=f'{label} target_{t} ({v:.3f})')

    if best_epoch_num is not None:
        plt.axvline(x=best_epoch_num, color='gray', linestyle='--', alpha=0.6,
                    label=f'Best Val Epoch ({best_epoch_num})')

    plt.axhline(y=0.0, color='black', linestyle=':', alpha=0.4, linewidth=1)
    plt.ylim(-0.2, 1.05)
    plt.title('Validation R² per Target vs. Epoch  (R² < -0.2 clipped)',
              fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('R²', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best', fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_mse_per_target(train_ptt, val_ptt, best_epoch_num, out_path):
    """Plots the train (solid) and val (dashed) MSE of each target vs epoch.

    Returns nothing; saves the figure to out_path.

    `train_ptt`, `val_ptt`: MSE per epoch and target, of shape (n_epochs, n_targets).
    `best_epoch_num`: the best-val epoch, drawn as a vertical line, or None.
    `out_path`: the PNG path.
    """
    epochs = np.arange(1, train_ptt.shape[0] + 1)
    n_targets = train_ptt.shape[1]

    plt.figure(figsize=(10, 6))
    for i in range(n_targets):
        c = TARGET_COLORS[i % len(TARGET_COLORS)]
        plt.plot(epochs, train_ptt[:, i], color=c, linewidth=2,
                 linestyle='-',  label=f'Train MSE target_{i}')
        plt.plot(epochs, val_ptt[:, i],   color=c, linewidth=2,
                 linestyle='--', label=f'Val   MSE target_{i}')

    if best_epoch_num is not None:
        plt.axvline(x=best_epoch_num, color='gray', linestyle='--', alpha=0.6,
                    label=f'Best Val Epoch ({best_epoch_num})')

    plt.title('Per-Target Train/Val MSE vs. Epoch', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MSE', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.legend(loc='best', fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


# ---------------------------------------------------------------------------
# Dataset grids: the first example of each pretraining and target dataset, before and after preprocessing
# ---------------------------------------------------------------------------
# The style is far_transfer's 3D scatter grid (scripts/python/make_plots.py, _build_static_2d_grid_fragment):
# 4 pretraining columns in 2 rows, a divider, and one target column; every point of the example, coloured by height
# with a truncated viridis.
# - Before preprocessing (raw units), as far_transfer draws raw data (unit_ticks=False): each cell has its own range,
#   the same on all three axes and centred on the example; unlike far_transfer, with tick labels (about 3 per axis).
# - After preprocessing, as far_transfer draws standardized data (unit_ticks=True): the same range on every axis of
#   every cell, with tick labels. far_transfer's range is [-2, 2], which fig2 keeps; fig1 uses [-4, 4], because the
#   streams and the anisotropic shapes reach |x| ~ 3.5 after preprocessing (the Gaussian ellipsoid's tails go further
#   and are not drawn).
# Example #1 is row 0 of the processed train split, which is row 0 of the raw file (the split keeps the file order)
# and, for CAMELS-SAM and Quijote, the first simulation of CosmoBench's raw train file.
_PSCRATCH = os.environ.get("PSCRATCH", "/pscratch/sd/m/mpettee")
COSMO_DATA_ROOT = os.environ.get("COSMO_DATA_ROOT", os.path.join(_PSCRATCH, "far_transfer", "processed"))
COSMO_RAW_ROOT = os.environ.get("COSMO_RAW_ROOT", os.path.join(_PSCRATCH, "far_transfer", "raw"))
_RAW_STREAMS = os.path.join(REPO_ROOT, "data/raw/streams")

# far_transfer's font (scripts/python/utils.py, pyplot()): Computer Modern without LaTeX. Applied only while a grid
# is drawn, so this module still sets no global style.
DATASET_GRID_RC = {"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True}


def _shape(column, label):
    """A cell of a pretraining dataset: its processed train split and its raw file, data/raw/<column>/<column>_10000.h5."""
    return (label, os.path.join(REPO_ROOT, "data/processed/shapes", f"{column}_10000", "streams/train/train_streams.hdf5"),
            (os.path.join(REPO_ROOT, "data/raw", column, f"{column}_10000.h5"), "Cartesian_data"))


# Each cell: (label, processed HDF5, (raw HDF5, raw layout)); None leaves the cell empty. A label's second line is
# drawn smaller. The raw layout is "Cartesian_data" (this repo's raw files) or the CosmoBench group prefix.
DATASET_GRIDS = {
    "fig1": dict(
        rows=[[_shape("3d_proxy_cube", "Cube"),
               _shape("3d_proxy_bounded_ball", "Bounded Ball"),
               _shape("3d_proxy_gaussian_ball", "Gaussian Ball"),
               _shape("3d_proxy_gaussian_ellipsoid", "Gaussian Ellipsoid")],
              [_shape("3d_proxy_bounded_ellipsoid", "Bounded Ellipsoid"),
               _shape("3d_proxy_box", "Box"),
               None,
               None]],
        targets=[("Stellar Streams",
                  os.path.join(REPO_ROOT, "data/processed/streams/prog_mass_3d_x_y_z_40/streams/train/train_streams.hdf5"),
                  (os.path.join(_RAW_STREAMS, "prog_mass_reg_dataset_40.h5"), "Cartesian_data")),
                 None],
        pretrain_title="Pretraining Data", lim=4),
    "fig2": dict(
        rows=[[_shape("3d_proxy_random_points", "Random points"),
               _shape("3d_proxy_gaussian_iso", "3D Gaussians\n(symmetric)"),
               _shape("3d_proxy_gaussian_aniso", "3D Gaussians\n(asymmetric)"),
               _shape("3d_proxy_sphere_shell", "Spherical Shells")],
              [_shape("3d_proxy_cellular_automata", "Cellular automata"),
               _shape("3d_proxy_lognormal", "Log-normal"),
               _shape("3d_proxy_shapenet", "ShapeNet"),
               _shape("3d_proxy_jetclass", "Particle Jets\n(JetClass)")]],
        targets=[("CAMELS-SAM\n" r"($\!\sim\!\!100$ Mpc-scale structure)",
                  os.path.join(COSMO_DATA_ROOT, "camels/train/data.h5"),
                  (os.path.join(COSMO_RAW_ROOT, "camels-sam/top5000_galaxies_train.hdf5"), "LH")),
                 ("Quijote\n" r"($\!\sim\!\!1$ Gpc-scale structure)",
                  os.path.join(COSMO_DATA_ROOT, "quijote/train/data.h5"),
                  (os.path.join(COSMO_RAW_ROOT, "quijote/top5000_halos_train.hdf5"), "BSQ"))],
        pretrain_title="Synthetic Pretraining Data", lim=2),
}


# Example index (0-based) drawn for a cell, by label; every other cell draws example #1 (index 0).
# Example #1 of the Gaussian ellipsoid is near the edge of its ranges (sigma = 28.5, 2.0, 0.11), so it looks like a
# line. Index 5830 has the sigmas closest to the median of the train split (20.6, 3.0, 1.1). Index i of the train
# split is index i of the raw file, so both grids draw the same example.
EXAMPLE_INDEX = {"Gaussian Ellipsoid": 5830}


def _first_example(cell, raw):
    """Reads the drawn example of a cell's dataset (example #1, or the EXAMPLE_INDEX entry of its label), without zero-padding rows; None if the file is missing.

    `cell`: a DATASET_GRIDS cell.
    `raw`: read the raw file instead of the processed train split.
    """
    label, processed, (raw_path, layout) = cell
    i = EXAMPLE_INDEX.get(label, 0)
    path = raw_path if raw else processed
    if not os.path.exists(path):
        return None
    with h5py.File(path, "r") as f:
        if not raw:
            points = f["data"][i][:, :3]
        elif layout == "Cartesian_data":
            points = f["Cartesian_data"][i][:, :3]
        else:
            # CosmoBench: one group per simulation, <layout>_<index>; the first one by index.
            first = min(f[layout].keys(), key=lambda g: int(g.split("_")[1]))
            g = f[layout][first]
            points = np.stack([g["X"][:], g["Y"][:], g["Z"][:]], axis=1)
    return points[~(points == 0).all(axis=1)]


def make_dataset_grid(name, output_path, raw=False):
    """Draws the 3D scatter grid of DATASET_GRIDS[name] in far_transfer's font (DATASET_GRID_RC); see _draw_dataset_grid."""
    with plt.rc_context(DATASET_GRID_RC):
        _draw_dataset_grid(name, output_path, raw)


def _draw_dataset_grid(name, output_path, raw=False):
    """Draws the 3D scatter grid of DATASET_GRIDS[name] and saves it as output_path and a .pdf next to it.

    Returns nothing. After preprocessing, prints how many points of each cell fall outside the figure's [-lim, lim]
    box (they are not drawn).

    `name`: 'fig1' (the stream pretraining datasets and the streams) or 'fig2' (the CosmoBench ones).
    `output_path`: the PNG path.
    `raw`: draw the examples before preprocessing, in raw units.
    """
    import matplotlib
    from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
    spec = DATASET_GRIDS[name]
    rows, targets, lim = spec["rows"], spec["targets"], spec["lim"]
    k = len(rows[0])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "viridis_capped", matplotlib.colormaps["viridis"](np.linspace(0.15, 0.85, 256)))
    width_ratios = [3] * k + [0.25, 3]
    # far_transfer's layout for a grid with tick labels: taller, with more row space, so the top row's tick labels
    # do not overlap the bottom row's titles.
    fig = plt.figure(figsize=(15.6 * sum(width_ratios) / 15.25, 7.3))
    gs = fig.add_gridspec(2, k + 2, width_ratios=width_ratios, wspace=0.12, hspace=0.06, top=0.86,
                          left=0.045, right=0.99, bottom=0.04)
    axes = [[fig.add_subplot(gs[row, col if col < k else col + 1], projection="3d") for col in range(k + 1)]
            for row in range(2)]

    def plot_cell(ax, cell):
        if cell is None:
            ax.set_axis_off()
            return
        label = cell[0]
        points = _first_example(cell, raw)
        if points is None:
            ax.text2D(0.5, 0.5, "pending", ha="center", va="center", transform=ax.transAxes)
        else:
            # far_transfer's axis convention: the plot's vertical axis is column 1, and column 2 is negated.
            x, y, z = points[:, 0], -points[:, 2], points[:, 1]
            if raw:
                ax.scatter(x, y, z, c=z, cmap=cmap, s=4, alpha=0.95, linewidths=0)
                # The same range on every axis, centred per axis, so the cube box shows the example's real anisotropy.
                half_range = max(np.ptp(x), np.ptp(y), np.ptp(z)) / 2
                for coord, set_lim in ((x, ax.set_xlim), (y, ax.set_ylim), (z, ax.set_zlim)):
                    mid = (coord.max() + coord.min()) / 2
                    set_lim(mid - half_range, mid + half_range)
                print(f"  {label.splitlines()[0]}: {len(points)} points")
            else:
                ax.scatter(x, y, z, c=z, cmap=cmap, s=4, alpha=0.95, linewidths=0, axlim_clip=True)
                for set_lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
                    set_lim(-lim, lim)
                n_out = int((np.abs(points) > lim).any(axis=1).sum())
                print(f"  {label.splitlines()[0]}: {len(points)} points, {n_out} outside the box")
        if "\n" in label:
            main, sub = label.split("\n", 1)
            ax.text2D(0.5, 1.12, main, fontsize=20, ha="center", va="top", transform=ax.transAxes)
            ax.text2D(0.5, 0.99, sub, fontsize=15, ha="center", va="top", transform=ax.transAxes)
        else:
            ax.text2D(0.5, 1.12, label, fontsize=20, ha="center", va="top", transform=ax.transAxes)
        # Tick labels as in far_transfer's unit_ticks grid. The plot's y is -(data z), so its tick labels are negated.
        # Raw units differ between datasets, so each raw cell gets about 3 ticks of its own.
        for axis, sign in ((ax.xaxis, 1), (ax.yaxis, -1), (ax.zaxis, 1)):
            axis.set_major_locator(MaxNLocator(3) if raw else MultipleLocator(lim // 2))
            axis.set_major_formatter(FuncFormatter(lambda v, _, s=sign: f"{s * v + 0:g}"))
            axis.set_tick_params(labelsize=9, pad=-2)
        ax.view_init(elev=18, azim=35)
        ax.set_box_aspect((1, 1, 1))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis._axinfo["grid"].update(color="#ddd", linewidth=0.4)
            axis.pane.set_alpha(0)

    for row, cells in enumerate(rows):
        for col, cell in enumerate(cells):
            plot_cell(axes[row][col], cell)
        plot_cell(axes[row][k], targets[row])

    fig.canvas.draw()
    # Divider between the pretraining columns and the target column, in the thin gap column.
    gap = gs[:, k].get_position(fig)
    bottom = gs[1, k].get_position(fig).y0
    fig.add_artist(Line2D([(gap.x0 + gap.x1) / 2] * 2, [bottom, 0.99], color="#999", linewidth=1.0,
                          transform=fig.transFigure))
    pretrain_box = gs[:, 0:k].get_position(fig)
    target_box = gs[:, k + 1].get_position(fig)
    fig.text((pretrain_box.x0 + pretrain_box.x1) / 2, 0.97, spec["pretrain_title"], ha="center", va="top", fontsize=25)
    fig.text((target_box.x0 + target_box.x1) / 2, 0.97, "Target Data", ha="center", va="top", fontsize=25)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    # far_transfer's fig_to_img and save_pdf: white background, tight bounding box, PNG at dpi 200.
    fig.savefig(output_path, dpi=200, facecolor="white", bbox_inches="tight")
    fig.savefig(os.path.splitext(output_path)[0] + ".pdf", format="pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path} and its .pdf")


def run_datasets(args):
    """Runs the `datasets` subcommand: draws each requested figure's dataset grid, before (<name>_datasets_raw.png)
    and after (<name>_datasets.png) preprocessing."""
    for name in args.figures:
        for raw, suffix in ((True, "_raw"), (False, "")):
            print(f"Dataset grid {name}, {'before' if raw else 'after'} preprocessing:")
            make_dataset_grid(name, os.path.join(args.output_dir, f"{name}_datasets{suffix}.png"), raw=raw)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main():
    """Parses the command line and runs the `gallery` or `streams` subcommand.

    Returns nothing.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    gallery = sub.add_parser('gallery', description=GALLERY_DESCRIPTION, help="Draw the proxy gallery")
    gallery.add_argument('--input_raw', required=True,
                         help='Raw HDF5 with Cartesian_data and pid, for the stream column, e.g. data/raw/streams/prog_mass_reg_dataset_10000.h5.')
    gallery.add_argument('--output_dir', default='figures')
    gallery.add_argument('--num_particles', type=int, default=4000)
    gallery.add_argument('--seed', type=int, default=0)
    gallery.add_argument('--rotated', action=argparse.BooleanOptionalAction, default=True,
                         help='Rotate the cube and the anisotropic shapes randomly, as training does (default: rotated; --no-rotated for axis-aligned).')

    streams = sub.add_parser('streams', description=STREAMS_DESCRIPTION, help="Draw the stream figures")
    streams.add_argument('--input_raw', type=str, required=True, help="Path to the raw HDF5 dataset")
    # Scaling plot (--plot_scaling).
    streams.add_argument('--plot_scaling', action='store_true', help="If set, loop over all streams and plot Mass vs. Eigenvalues")
    streams.add_argument('--output_scaling', type=str, default="mass_vs_lambda.png", help="Output path for the scaling plot")
    streams.add_argument('--mass_key', type=str, default="pid", help="HDF5 key for progenitor mass in raw data (default: pid)")
    # Single-stream figure (--plot_stream_beauty).
    streams.add_argument('--plot_stream_beauty', action='store_true',
                         help="If set, plot a presentation-quality single stream (dark bg, PCA coloring)")
    streams.add_argument('--output_stream_beauty', type=str, default=None,
                         help="Output path for the beauty stream plot (default: stream_beauty_idx<N>.png)")
    streams.add_argument('--beauty_stream_idx', type=int, default=0,
                         help="Index of the stream to visualize in beauty mode (default: 0)")
    streams.add_argument('--beauty_cmap', type=str, default="plasma",
                         help="Colormap for beauty stream particles (default: plasma)")
    streams.add_argument('--beauty_mw_potential', action='store_true',
                         help="If set, overlay MW potential as background colormap (uses real galactocentric coordinates)")
    streams.add_argument('--beauty_planes', type=str, nargs='+', default=['xy', 'xz', 'yz'],
                         choices=['xy', 'xz', 'yz', 'all'],
                         help="Which projection planes to show (default: xy xz yz). Use 'all' for all three.")

    datasets = sub.add_parser('datasets', help="Draw the 3D scatter grids of example #1 of each dataset, before and after preprocessing",
                              description=_draw_dataset_grid.__doc__)
    datasets.add_argument('--figures', nargs='+', choices=list(DATASET_GRIDS), default=list(DATASET_GRIDS),
                          help="fig1: the stream pretraining datasets and the streams; fig2: the CosmoBench ones")
    datasets.add_argument('--output_dir', default=os.path.join(REPO_ROOT, 'figures'))

    args = parser.parse_args()
    if args.command == 'gallery':
        run_gallery(args)
    elif args.command == 'datasets':
        run_datasets(args)
    else:
        run_streams(args)


if __name__ == '__main__':
    main()
