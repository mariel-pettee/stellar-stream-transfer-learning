"""DeepSets: the model, its dataset, training and shared-test evaluation. Also the hparams.json writer of the OmniLearned runners.

Subcommands:
    python src/model.py train --data_dir <dataset folder> [...]
        Trains a DeepSets regressor. Writes results/, checkpoints/, loss_curve.png and loss_curve_test.png in the current directory.
    python src/model.py eval-shared --dataset_size N --run_idx I [...]
        Scores a trained DeepSets checkpoint on the shared test set.

scripts/train_omnilearned.sh imports write_hparams from this module.
"""
import argparse
import glob
import inspect
import json
import os
import random
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchinfo import summary

from utils import (DEFAULT_TASK, EVAL_DATASET_SIZE, SHARED_TEST_CSV, TASKS, get_processed_dir, get_run_dir, get_shared_test_dir,
                   load_targets, shared_test_file, split_file, target_stats, validate_dataset_size)


# ---------------------------------------------------------------------------
# Model and data
# ---------------------------------------------------------------------------

class DeepSetsRegressor(nn.Module):
    """DeepSets regressor: a per-particle MLP encoder, mean + max + std pooling over particles, then an MLP head with one output.

    `input_dim`: the features per particle, 3 for x, y, z.
    `hidden_dim`: the encoder width, train's --hidden_dim (1024 by default there).
    """
    def __init__(self, input_dim, hidden_dim=128):
        super(DeepSetsRegressor, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # The head takes the three pooled vectors (mean, max, std) concatenated, 3 * hidden_dim.
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * 3, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        """[batch, n_particles, input_dim] -> [batch, 1], the predicted z-scored target."""
        features = self.encoder(x) # -> [Batch, N, Hidden]

        # Pool over the particle axis; std is the population std (unbiased=False).
        mean_pool = torch.mean(features, dim=1)
        max_pool = torch.max(features, dim=1)[0]
        std_pool = torch.std(features, dim=1, unbiased=False)

        global_feature = torch.cat([mean_pool, max_pool, std_pool], dim=1)

        mass = self.regressor(global_feature)
        return mass


class StreamDataset(Dataset):
    """One split file, as (normalized inputs, z-scored target, original_idx) items.

    The split files are the ones OmniLearned reads, written by data.py prepare (see the split-file section of utils.py).

    `h5_path`: a split file, as from split_file or shared_test_file.
    """
    def __init__(self, h5_path):
        self.h5_path = str(h5_path)
        self.file = None
        if not Path(self.h5_path).exists():
            raise FileNotFoundError(f"file not found: {self.h5_path}")
        with h5py.File(self.h5_path, 'r') as f:
            self.original_idx = f['original_idx'][:]
        print(f"{self.h5_path}: {len(self.original_idx)} streams, "
              f"original_idx {self.original_idx.min()} to {self.original_idx.max()}")

    def __len__(self):
        """Number of streams in the split."""
        return len(self.original_idx)

    def __getitem__(self, idx):
        """(inputs, target, original_idx) of the idx-th stream; the file is opened on first use, in each DataLoader worker."""
        if self.file is None:
            self.file = h5py.File(self.h5_path, 'r')
        data = torch.tensor(self.file['data'][idx], dtype=torch.float32)
        label = torch.tensor(self.file['pid'][idx], dtype=torch.float32)
        return data, label, int(self.original_idx[idx])

    def __del__(self):
        """Closes the HDF5 file if it was opened."""
        if self.file is not None:
            self.file.close()


# ---------------------------------------------------------------------------
# train: DeepSets training
# ---------------------------------------------------------------------------

def set_random_seed(seed):
    """Seeds random, numpy and torch, and makes cuDNN deterministic, so a run is reproducible.

    Returns nothing; a negative seed leaves everything unseeded.

    `seed`: the seed, 42 + run_idx in train.
    """
    if seed >= 0:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    """DataLoader worker_init_fn: seeds numpy and random in each worker from torch's per-worker seed.

    Returns nothing.

    `worker_id`: the worker index DataLoader passes; unused, since torch.initial_seed() already differs per worker.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def run_evaluation(model, loader, device, criterion, target_mean, target_std):
    """Runs the model over one split and maps everything back to raw target units.

    Returns (predictions, targets, stream indices, MSE).

    `model`: the DeepSetsRegressor.
    `loader`: the DataLoader of the split, yielding (inputs, z-scored targets, stream indices).
    `device`: 'cuda' or 'cpu'.
    `criterion`: the loss, nn.MSELoss.
    `target_mean`, `target_std`: the train split's target statistics the targets were z-scored with.
    """
    model.eval()
    total_loss = 0
    total = 0

    all_preds = []
    all_targets = []
    all_indices = []

    with torch.no_grad():
        for batch_data, batch_labels, batch_ids in loader:
            batch_data = batch_data.to(device)
            batch_labels = batch_labels.to(device).view(-1, 1)

            outputs = model(batch_data)
            loss = criterion(outputs, batch_labels)
            total_loss += loss.item() * batch_labels.size(0)
            total += batch_labels.size(0)

            all_preds.append(outputs.view(-1).cpu().numpy())
            all_targets.append(batch_labels.view(-1).cpu().numpy())
            all_indices.append(batch_ids.cpu().numpy())

    avg_loss = total_loss / total

    return (np.concatenate(all_preds) * target_std + target_mean,
            np.concatenate(all_targets) * target_std + target_mean,
            np.concatenate(all_indices),
            avg_loss * target_std ** 2)


def train(args):
    """Trains a DeepSets regressor and scores its last and best-val epochs on the run's own test split.

    Returns nothing. Writes, in the current directory: checkpoints/checkpoint_latest.pth and checkpoints/best_model_epoch_<E>.pt;
    results/loss_history.csv, results/test_last_epoch<N>.csv, results/test_best_epoch<E>.csv and the two pred_vs_true PNGs;
    loss_curve.png and loss_curve_test.png. All losses are in raw target units.

    `args`: the train subcommand's namespace.
    """
    # Import here, not at the top, so that an import of this module for write_hparams does not load matplotlib.
    from plotting import plot_deepsets_loss_curve, plot_deepsets_test_loss_curve, plot_pred_vs_true_worst

    base_seed = 42
    current_seed = base_seed + args.run_idx
    set_random_seed(current_seed)

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    # --- Config ---
    DATA_DIR = args.data_dir
    BATCH_SIZE = args.batch_size
    LR = args.lr
    EPOCHS = args.epochs
    INPUT_DIM = args.input_dim

    print(f"Running Environment: Device={DEVICE}")
    print(f"Hyperparams: Seed={current_seed}, Input_Dim={INPUT_DIM}, Epochs={EPOCHS}")

    # --- Data Loading ---
    # data.py prepare already normalized the inputs and z-scored the target with the train split's stats.
    train_dataset = StreamDataset(split_file(DATA_DIR, 'train'))
    val_dataset = StreamDataset(split_file(DATA_DIR, 'val'))
    test_dataset = StreamDataset(split_file(DATA_DIR, 'test'))
    target_mean, target_std = target_stats(DATA_DIR)
    print(f"Target z-scored with the train split's mean {target_mean:.6f}, std {target_std:.6f}")

    g = torch.Generator()
    g.manual_seed(current_seed)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=args.num_workers, worker_init_fn=seed_worker, generator=g)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=args.num_workers, worker_init_fn=seed_worker, generator=g)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=args.num_workers, worker_init_fn=seed_worker, generator=g)

    # --- Model Setup ---
    model = DeepSetsRegressor(input_dim=INPUT_DIM, hidden_dim=args.hidden_dim).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.MSELoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4)

    print("=== Architecture Summary ===")
    print(summary(model, input_size=(BATCH_SIZE, 4000, INPUT_DIM)))

    train_loss_history = []
    val_loss_history = []
    test_loss_history = []

    best_val_loss = float('inf')
    best_epoch = 0
    best_model_path = "checkpoints/best_model.pth"
    latest_ckpt_path = "checkpoints/checkpoint_latest.pth"
    start_epoch = 0

    # --- Resume ---
    if args.resume and os.path.isfile(latest_ckpt_path):
        print(f"Resuming from checkpoint: {latest_ckpt_path}")
        ckpt = torch.load(latest_ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_val_loss = ckpt['best_val_loss']
        best_epoch = ckpt['best_epoch']
        train_loss_history = ckpt['train_loss_history']
        val_loss_history = ckpt['val_loss_history']
        test_loss_history = ckpt['test_loss_history']
        print(f"Resumed from epoch {ckpt['epoch'] + 1}, best_val_loss={best_val_loss:.4f}")
    elif args.resume:
        print(f"--resume set but no checkpoint found at {latest_ckpt_path}, starting from scratch.")

    # --- Training Loop ---
    for epoch in range(start_epoch, EPOCHS):
        # 1. Training Phase
        model.train()
        total_train_loss = 0
        train_total = 0

        for batch_data, batch_labels, _ in train_loader:
            batch_data = batch_data.to(DEVICE)
            batch_labels = batch_labels.to(DEVICE).view(-1, 1)

            optimizer.zero_grad()
            outputs = model(batch_data)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * batch_labels.size(0)
            train_total += batch_labels.size(0)

        avg_train_loss = total_train_loss / train_total * target_std ** 2

        # 2. Validation and test losses, logged every epoch.
        _, _, _, avg_val_loss = run_evaluation(model, val_loader, DEVICE, criterion, target_mean, target_std)
        _, _, _, avg_test_loss = run_evaluation(model, test_loader, DEVICE, criterion, target_mean, target_std)

        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_model_path)
            indicator = " [Best Model Saved]"
        else:
            indicator = ""

        train_loss_history.append(avg_train_loss)
        val_loss_history.append(avg_val_loss)
        test_loss_history.append(avg_test_loss)

        # Latest checkpoint, for --resume.
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch,
            'train_loss_history': train_loss_history,
            'val_loss_history': val_loss_history,
            'test_loss_history': test_loss_history,
        }, latest_ckpt_path)

        print(f"Epoch [{epoch+1}/{EPOCHS}] Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | "
              f"Test Loss: {avg_test_loss:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}{indicator}")

    print("\n" + "="*40)
    print("TRAINING FINISHED. EVALUATING TEST SET...")
    print("="*40)

    print(f"Evaluation: Final Trained Model (Epoch {EPOCHS})")
    l_preds, l_targets, l_ids, l_loss = run_evaluation(model, test_loader, DEVICE, criterion, target_mean, target_std)
    plot_pred_vs_true_worst(l_targets, l_preds, l_ids, EPOCHS, f"./results/pred_vs_true_last_{EPOCHS}.png")
    pd.DataFrame({'ID': l_ids, 'True': l_targets, 'Pred': l_preds}).to_csv(f"results/test_last_epoch{args.epochs}.csv", index=False)

    print(f"Evaluation: Best Validated Model (from Epoch {best_epoch})")
    model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
    b_preds, b_targets, b_ids, b_loss = run_evaluation(model, test_loader, DEVICE, criterion, target_mean, target_std)
    plot_pred_vs_true_worst(b_targets, b_preds, b_ids, best_epoch, f"./results/pred_vs_true_best_{best_epoch}.png")
    pd.DataFrame({'ID': b_ids, 'True': b_targets, 'Pred': b_preds}).to_csv(f"results/test_best_epoch{best_epoch}.csv", index=False)

    print("Renamed the Best Validated Model")
    best_model_path_new = f"checkpoints/best_model_epoch_{best_epoch}.pt"
    os.rename(best_model_path, best_model_path_new)

    plot_deepsets_loss_curve(train_loss_history, val_loss_history)
    plot_deepsets_test_loss_curve(test_loss_history)

    loss_summary = pd.DataFrame({
        'Epoch': range(1, EPOCHS + 1),
        'Train_Loss': train_loss_history,
        'Val_Loss': val_loss_history,
        'Test_Loss': test_loss_history
    })
    loss_summary.to_csv("results/loss_history.csv", index=False)

    print("\n[Final Metrics on Test Set]")
    print(f"Last Epoch -> Loss: {l_loss:.4f}")
    print(f"Best Epoch -> Loss: {b_loss:.4f}")
    print("Results saved to 'results' and 'checkpoints' folders.")


# ---------------------------------------------------------------------------
# eval-shared: score a trained DeepSets run on the shared test set
# ---------------------------------------------------------------------------

def hidden_dim_from_checkpoint(state_dict, override):
    """Reads the DeepSets hidden width from the checkpoint weights rather than the folder name, so any width and any folder suffix works.

    Returns hidden_dim; raises ValueError if `override` disagrees with it.

    `state_dict`: the DeepSets state_dict; encoder.0 is Linear(input_dim, hidden_dim), so its weight is [hidden_dim, input_dim].
    `override`: --hidden_dim, or None to skip the check.
    """
    hidden_dim = int(state_dict["encoder.0.weight"].shape[0])
    if override is not None and override != hidden_dim:
        raise ValueError(f"--hidden_dim {override} disagrees with the checkpoint ({hidden_dim})")
    return hidden_dim


def find_checkpoint(run_dir):
    """Finds the best-val checkpoint that train saved and renamed after training.

    Returns the path of the one checkpoints/best_model_epoch_*.pt; raises if there is none or more than one.

    `run_dir`: the run_<idx> folder.
    """
    matches = sorted(glob.glob(os.path.join(str(run_dir), 'checkpoints', 'best_model_epoch_*.pt')))
    if not matches:
        raise FileNotFoundError(f"No best_model_epoch_*.pt found under {run_dir}/checkpoints/")
    if len(matches) > 1:
        raise RuntimeError(f"Expected exactly one best_model_epoch_*.pt under {run_dir}/checkpoints/, found {matches}")
    return matches[0]


def read_own_best_val(run_dir):
    """Reads the best-val epoch and loss that train already selected; nothing is re-selected here.

    Returns (epoch, val_loss) of the lowest-Val_Loss row of results/loss_history.csv.

    `run_dir`: the run_<idx> folder.
    """
    csv_path = os.path.join(str(run_dir), 'results', 'loss_history.csv')
    df = pd.read_csv(csv_path)
    best_idx = df['Val_Loss'].idxmin()
    return int(df.loc[best_idx, 'Epoch']), float(df.loc[best_idx, 'Val_Loss'])


def eval_shared(args):
    """Scores one DeepSets run on the shared test set (the test split of --eval_dataset_size) instead of its own test split.

    It reads the run's own size's copy of that set, data/processed/streams/<dataset>/shared_test<N>/, which data.py prepare normalized with this size's train stats, as OmniLearned's evaluation does.
    The checkpoint is still the run's own best-val epoch, as train selected it.

    Returns nothing; writes loss_history.csv (best-val epoch, its val loss and the shared test MSE) and predictions.npz, both in raw units, to the run's shared_test<N>/, or skips with a warning if the run folder does not exist.

    `args`: the eval-shared subcommand's namespace.
    """
    validate_dataset_size(args.dataset_size)
    validate_dataset_size(args.eval_dataset_size)

    run_dir = get_run_dir(args.repo_root, args.target_columns, args.dataset_size, args.target_model, args.run_idx, args.task)
    if not os.path.isdir(run_dir):
        print(f"Warning: {run_dir} does not exist. Skipping.")
        return

    data_dir = get_processed_dir(args.repo_root, args.target_columns, args.dataset_size, args.task)
    target_mean, target_std = target_stats(data_dir)
    shared_test_path = shared_test_file(data_dir, args.eval_dataset_size)
    shared_test = StreamDataset(shared_test_path)

    ckpt_path = find_checkpoint(run_dir)
    best_epoch, best_val = read_own_best_val(run_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state_dict = torch.load(ckpt_path, map_location=device)
    hidden_dim = hidden_dim_from_checkpoint(state_dict, args.hidden_dim)
    model = DeepSetsRegressor(args.input_dim, hidden_dim).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    # Predictions and targets, mapped back from z-scores to raw units.
    # The targets are read in float64 from the file, not from the float32 batches.
    preds = []
    with torch.no_grad():
        for xb, _, _ in DataLoader(shared_test, batch_size=args.batch_size, shuffle=False):
            preds.append(model(xb.to(device)).view(-1).cpu())
    preds = torch.cat(preds).numpy().astype(np.float64) * target_std + target_mean
    y = load_targets(shared_test_path) * target_std + target_mean
    test_mse = float(np.mean((preds - y) ** 2))

    out_dir = get_shared_test_dir(args.repo_root, args.target_columns, args.dataset_size, args.target_model, args.run_idx,
                                  eval_dataset_size=args.eval_dataset_size, task=args.task)
    out_path = out_dir / SHARED_TEST_CSV
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"Epoch": best_epoch, "Val_Loss": best_val, "Test_Loss": test_mse}]).to_csv(out_path, index=False)

    # Per-stream predictions under the same keys as OmniLearned's outputs__streams_*.npz, read downstream by evaluate.py bootstrap.
    npz_path = out_path.parent / "predictions.npz"
    np.savez(npz_path, prediction=preds, pid=y)

    print(f"[{run_dir}] shared test_{args.eval_dataset_size} MSE = {test_mse:.4f} "
          f"(own best_val={best_val:.4f} @ epoch {best_epoch}) -> {out_path}")


# ---------------------------------------------------------------------------
# hparams.json of the OmniLearned runners
# ---------------------------------------------------------------------------
# write_hparams reads the defaults by live introspection of ``omnilearned.cli.train`` (the Typer command), so they cannot drift out of sync with the installed CLI.
# It must be ``omnilearned.cli.train``, NOT ``omnilearned.train.run``, because the two have diverged: cli.py has lr=5e-5, wd=0.0, warmup_epoch=0, while train.run has lr=5e-4, wd=0.3, warmup_epoch=1.
# The shell scripts call ``omnilearned train ...``, which runs the CLI, so cli.py is the ground truth for defaults.
# For each param in OmniLearned's real signature the JSON records ``value`` (what is in effect during training) and ``cli_default`` (True iff that value matches the CLI default).

def _true_cli_defaults() -> dict[str, Any]:
    """Snapshots the defaults of OmniLearned's CLI ``train`` command at call time.

    Returns {param_name: default} for every param that has a default, unwrapped from Typer's OptionInfo.

    The import is inside the function, so this module imports even where ``omnilearned`` is not yet on ``sys.path``.
    """
    from omnilearned.cli import train as _cli_train

    result = {}
    for name, p in inspect.signature(_cli_train).parameters.items():
        if p.default is inspect.Parameter.empty:
            continue
        raw = p.default
        # Typer stores the actual default in OptionInfo.default.
        result[name] = raw.default if hasattr(raw, "default") else raw
    return result


def build_hparams(
    explicit: Mapping[str, Any],
    slurm: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds the hparams dict that write_hparams writes to disk.

    Returns {"omnilearned_params": {name: {"value": ..., "cli_default": ...}}, "slurm": {...}}, the params that differ from the CLI default first; "slurm" only if given.

    `explicit`: {param_name: value} for the params the runner's ``omnilearned train`` command passes; the rest take the CLI default.
    `slurm`: the slurm metadata to record, or None.
    """
    defaults = _true_cli_defaults()

    hp: dict[str, dict[str, Any]] = {}
    for key, default_val in defaults.items():
        val = explicit[key] if key in explicit else default_val
        hp[key] = {"value": val, "cli_default": val == default_val}

    # An explicit key not in OmniLearned's signature (a typo or a placeholder for a future param) is recorded with cli_default False, so it shows in the JSON instead of being silently dropped.
    for key, val in explicit.items():
        if key not in hp:
            hp[key] = {"value": val, "cli_default": False}

    # Params that differ from the CLI default first, then the defaults, for human review; the sort is stable, so each group keeps its order.
    hp = dict(sorted(hp.items(), key=lambda kv: kv[1]["cli_default"]))

    out: dict[str, Any] = {"omnilearned_params": hp}
    if slurm is not None:
        out["slurm"] = dict(slurm)
    return out


def write_hparams(
    output_path: str,
    explicit: Mapping[str, Any],
    slurm: Mapping[str, Any] | None = None,
    echo: bool = True,
) -> dict[str, Any]:
    """Builds the hparams dict and writes it to ``output_path`` as JSON.

    Returns the dict; with echo, also prints it.

    `output_path`: the JSON file to write, hparams.json in the runners.
    `explicit`, `slurm`: passed to build_hparams.
    `echo`: also print the JSON to stdout.
    """
    d = build_hparams(explicit, slurm=slurm)
    with open(output_path, "w") as f:
        json.dump(d, f, indent=2)
    if echo:
        print("===== hparams =====")
        print(json.dumps(d, indent=2))
        print("===================")
    return d


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args():
    """Reads the subcommand and its options from the command line.

    Returns the argparse namespace; its `func` is the subcommand's function.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train a DeepSets regressor in the current directory",
                       description="Training script for DeepSets Regressor")
    p.add_argument('--data_dir', type=str, required=True, help="The dataset folder, data/processed/streams/<dataset>/; its streams/<split>/ files are read")
    p.add_argument('--batch_size', type=int, default=32, help="Batch size for training")
    p.add_argument('--input_dim', type=int, default=3, help="Dimension of the input dataset")
    p.add_argument('--lr', type=float, default=1e-3, help="Learning rate")
    p.add_argument('--epochs', type=int, default=100, help="Number of training epochs")
    p.add_argument('--run_idx', type=int, default=0, help="The run index; the random seed is 42 + run_idx")
    p.add_argument('--num_workers', type=int, default=7, help="number of workers used in dataloader, should be lower than the number of cpus per task in sbatch script")
    p.add_argument('--hidden_dim', type=int, default=1024, help="hidden width of the DeepSets MLP; 1024 is the default")
    p.add_argument('--resume', action='store_true', help="Resume training from checkpoints/checkpoint_latest.pth if it exists")
    p.set_defaults(func=train)

    p = sub.add_parser("eval-shared", help="score a trained DeepSets run on the shared test set",
                       description=eval_shared.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--repo_root', type=str, default="..")
    p.add_argument('--target_columns', type=str, default="3d_x_y_z")
    p.add_argument('--task', type=str, choices=list(TASKS), default=DEFAULT_TASK)
    p.add_argument('--dataset_size', type=int, required=True,
                   help="dataset_size the checkpoint was trained on (locates the run and its data folder)")
    p.add_argument('--target_model', type=str, default="deepsets")
    p.add_argument('--run_idx', type=int, required=True)
    p.add_argument('--eval_dataset_size', type=int, default=EVAL_DATASET_SIZE,
                   help="dataset_size whose test split is used as the shared/fixed evaluation set")
    p.add_argument('--hidden_dim', type=int, default=None,
                   help="optional check: read from the checkpoint; an explicit value that disagrees is an error")
    p.add_argument('--input_dim', type=int, default=3)
    p.add_argument('--batch_size', type=int, default=32)
    p.set_defaults(func=eval_shared)

    return parser.parse_args()


def main():
    """Runs the subcommand given on the command line."""
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
