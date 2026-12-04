# Borrowed Models & Synthetic Pre-Training: Efficient Alternatives to Domain-Specific Foundation Models

[![arXiv](https://img.shields.io/badge/arXiv-2611.36663-b31b1b.svg)](https://arxiv.org/abs/2611.36663)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Jianhao Wu** [![ORCID](https://img.shields.io/badge/ORCID-0009--0000--7431--7885-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0000-7431-7885) (UW–Madison) · **Vinicius Mikuni** [![ORCID](https://img.shields.io/badge/ORCID-0000--0002--1579--2421-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0002-1579-2421) (Nagoya University) · **Benjamin Nachman** [![ORCID](https://img.shields.io/badge/ORCID-0000--0003--1024--0932-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0003-1024-0932) (Stanford University & SLAC) · **Mariel Pettee** [![ORCID](https://img.shields.io/badge/ORCID-0000--0001--9208--3218-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0001-9208-3218) (UW–Madison)

Astrophysicists cannot always find suitable in-domain foundation models to accelerate their model training. Then there can be two ways: **to borrow** foundation models from other physics domains like high energy physics, or **to pre-train light-weighted** foundation models with synthetic datasets like geometry shapes.

Can both ways work (at least better than from scratch)? Which one should be our preference? We answered these two questions by a simple stellar stream benchmark task in astrophysics: using the final spatial positions of stars, to infer the initial progenitor mass of the stellar stream.

<p align="center">
  <img src="figures/stream_beauty_idx0.png" width="700"
alt="2D projection of a stellar stream within Milky Way potential">
  <br>
  <em>2D projection of a stellar stream within Milky Way potential</em>
</p>

---
## Repo Overview

This repo covers three parts: 
- the scripts to reproduce and post-process both the stream simulations and the geometry datasets
- the scripts to train the geometry pre-trained models, fine-tune and evaluate different models on the same test set.
- the scripts to generate the figures shown in the paper, including the $R^2$ comparison among different models, the visualization for different geometry shapes, and other visualization figures.

For the main $R^2$ comparison figure, we also include a jupyter notebook for quick reproduction: this jupyter notebook can be run without running the training scripts by yourself, since we have uploaded the training result cache files to this repo, too.

### Installation
Firstly, create a conda environment and install the basic packages besides those associated with OmniLearned:
```
module load conda
mamba create -n stream_transfer_learning python=3.11
mamba activate stream_transfer_learning
pip install -e .
python -m ipykernel install --user --name stream_transfer_learning --display-name stream_transfer_learning # For using interactive jupyter notebook
```

Secondly, download the OmniLearned package and also install its dependencies:
```
git clone https://github.com/ViniciusMikuni/OmniLearned.git
cd OmniLearned
pip install -e .
```

Thirdly, load the texlive module before generating figures:
```
module load texlive/2024
```

[Optional] Modify the OmniLearned src code to include "streams" dataset type, if you want to re-run the training scripts!  

## Reproduction of stream simulations & geometry datasets

### Stream Simulations

Firstly, we need to do the simulation with GALA. This submits one CPU job per dataset size:
```
cd /path/to/Stream_Transfer_Learning
bash scripts/generate_data.sh streams
```
The stream files go to `data/raw/streams/`.
Secondly, we need to make the raw simulation dataset suitable for training (for OmniLearned and DeepSets):
```
bash scripts/preprocess_data.sh streams
```

### Geometry datasets

The first command draws each of the 6 geometry shapes' raw point clouds into `data/raw/3d_proxy_<shape>/`. The second splits and normalizes them for pretraining. The three anisotropic shapes (box, bounded ellipsoid, Gaussian ellipsoid) are drawn with all three axes as targets, and only the longest axis is kept as the regression target, so every shape has one target. The second command also makes the stream eigenvalue dataset from the N=10000 stream simulations, with the longest axis as regression target, so run it after the stream preprocessing:
```
bash scripts/generate_data.sh shapes
bash scripts/preprocess_data.sh shapes
```

## Pre-training the geometry models & fine-tuning and evaluating all the models.

### Pre-training the geometry models

```
cd /path/to/Stream_Transfer_Learning
for proxy in cube bounded_ball gaussian_ball gaussian_ellipsoid bounded_ellipsoid box eigen_lambda1; do
    bash scripts/train_omnilearned.sh proxy_pretrain "$proxy"
done
```
### Fine-tuning and evaluating models

#### Fine-tuning the geometry pre-trained models

```
cd /path/to/Stream_Transfer_Learning
for proxy in cube bounded_ball gaussian_ball gaussian_ellipsoid bounded_ellipsoid box eigen_lambda1; do
    for s in 40 100 300 1000; do
        DATASET_SIZE="$s" bash scripts/train_omnilearned.sh proxy_finetune "$proxy"
    done
done
```

#### Other Deep Learning models (scratch and physics pre-trained models)
```
cd /path/to/Stream_Transfer_Learning
for s in 40 100 300 1000; do
    # OmniLearned from scratch: lr 5e-5 (default), plus 1e-5, 1e-4, 5e-4 and 1e-3
    DATASET_SIZE="$s" bash scripts/train_omnilearned.sh scratch
    for lr in 1e-5 1e-4 5e-4 1e-3; do
        LR="$lr" MODEL_SUFFIX="_lr$lr" DATASET_SIZE="$s" bash scripts/train_omnilearned.sh scratch
    done

    # OmniLearned physics pre-trained models
    ## Jet physics
    DATASET_SIZE="$s" bash scripts/train_omnilearned.sh jet
    ## Cosmology (from OmniCosmos)
    DATASET_SIZE="$s" bash scripts/train_omnilearned.sh camels
    DATASET_SIZE="$s" bash scripts/train_omnilearned.sh quijote

    # DeepSets baseline (hidden 1024): lr 1e-3 (default), plus 1e-4, 5e-4, 5e-3 and 1e-2
    DATASET_SIZE="$s" bash scripts/train_deepsets.sh
    for lr in 1e-4 5e-4 5e-3 1e-2; do
        LR="$lr" MODEL_SUFFIX="_lr$lr" DATASET_SIZE="$s" bash scripts/train_deepsets.sh
    done
done
```

#### Evaluation and non-DL baselines

Each DL training job evaluates its run on the shared test set when training ends (`scripts/evaluate_run.sh <run_dir>`). So you only need to evaluate the two non-DL baselines, which need no training: average (it does not show up in the R² figure, since its R² is zero) and eigenvalue_regression:
```
cd /path/to/Stream_Transfer_Learning
bash scripts/evaluate_run.sh baselines
```
To evaluate again, use `bash scripts/evaluate_run.sh <run_dir>...` for given runs, or `bash scripts/evaluate_run.sh all` for every finished run that has no evaluation yet.

## Generation of the figures

### The main $R^2$ comparison figure

Only the $R^2$ figure can be generated without downloading additional datasets! See [reproduce_main_figure.ipynb](reproduce_paper_results/reproduce_main_figure.ipynb) for quick generation and interactive view!

Before running the ipynb, please extract the results archive file:
```
cd /path/to/Stream_Transfer_Learning
tar -xzf paper_runs.tar.gz
```

### Gallery for geometry datasets

- To generate the combined figure including the 6 geometry shapes, plus one chosen simulated stream with the largest PCA scale and the progenitor mass shown respectively:
```
cd /path/to/Stream_Transfer_Learning
python src/plotting.py gallery --input_raw data/raw/streams/prog_mass_reg_dataset_10000.h5
```

### Other visualization figures

- The progenitor mass vs stream eigenvalues
```
cd /path/to/Stream_Transfer_Learning
cd figures
python ../src/plotting.py streams --input_raw ../data/raw/streams/prog_mass_reg_dataset_10000.h5 --plot_scaling
```

- The rendering image for one single stream inside MW
```
cd /path/to/Stream_Transfer_Learning
cd figures
python ../src/plotting.py streams --input_raw ../data/raw/streams/prog_mass_reg_dataset_10000.h5 --plot_stream_beauty --beauty_mw_potential --beauty_planes xy
```

## Citation

```bibtex
@misc{wu2026borrowedmodelssynthetic,
      title={Borrowed Models \& Synthetic Pre-Training: Efficient Alternatives to Domain-Specific Foundation Models},
      author={Jianhao Wu and Vinicius Mikuni and Benjamin Nachman and Mariel Pettee},
      year={2026},
      eprint={2611.36663},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2611.36663},
}
```
