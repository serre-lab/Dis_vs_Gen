# Not Too Generative, Not Too Discriminative: The Human Alignment Sweet Spot

**Jorge Chang Ortega, Bastien Le Lan, Thomas Serre, Victor Boutin**

[![arXiv](https://img.shields.io/badge/arXiv-2605.23819-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.23819) **Paper:** [arxiv.org/abs/2605.23819](https://arxiv.org/abs/2605.23819)

<p align="center">
  <img src="figs/fig1.png" width="650" alt="JEMs trained along the generative-discriminative continuum (alpha from 0 to 1) and the six human-alignment benchmarks">
</p>

## Overview

Are human-like visual representations better explained by discriminative or generative learning? We use Joint Energy-Based Models (JEMs) to interpolate continuously between discriminative and generative training within a fixed architecture, isolating the effect of the learning objective. Across six human-alignment benchmarks (perceptual similarity, gloss perception, human response uncertainty, robustness, shape-texture cue conflict, and diagnostic feature attribution), human alignment is consistently maximized at intermediate points of the generative-discriminative continuum rather than at either endpoint.

This repository contains the code to train the JEMs. It builds on the original [JEM code](https://github.com/wgrathwohl/JEM).

| File | Description |
| --- | --- |
| `train_ebm.py` | Pixel-space JEM training on CIFAR-10 and Gloss |
| `train_ebm_imagenet.py` | Latent-space JEM training on ImageNet (frozen Stable Diffusion VAE) |
| `wideresnet.py` | Wide ResNet energy function for CIFAR-10 and Gloss |
| `wideresnet_vae.py` | Wide ResNet energy function for VAE latents |
| `wideresnet_transform.py` | U-Net/transformer backbone (not used by the scripts above) |
| `vae_kl.py` | Frozen [`stabilityai/sd-vae-ft-mse`](https://huggingface.co/stabilityai/sd-vae-ft-mse) wrapper |
| `gloss_dataset.py`, `imagenet_dataset.py` | Dataset loaders |
| `norms.py`, `plot_utils.py` | Normalization layers and training-curve plots |

## Setup

Python 3.9+ and a CUDA GPU are required.

```bash
pip install torch torchvision numpy tqdm matplotlib clean-fid   # all models
pip install pandas scikit-image                                  # Gloss
pip install diffusers transformers accelerate                    # ImageNet
```

The ImageNet script downloads the VAE from the Hugging Face Hub on first run.

## Data

- **CIFAR-10** is downloaded automatically to `--data_root`.
- **Gloss** ([Storrs et al., 2021](https://www.nature.com/articles/s41562-021-01097-6)): `--data_root` must contain the rendered images (`rgb_<scene_num>.png`) and `image_information.csv`, with one row per image and the columns `scene_num` and `gloss_cat`.
- **ImageNet (ILSVRC 2012)**, from [image-net.org](https://image-net.org): `--data_root` must contain `train/` (one folder per class) and `val/` (the validation images). `val/val_map.txt` lists one `<image filename> <class index>` per line, with class indices in sorted synset order. Use `--val_map` to point to a different file.

## Training

The loss is set by `α`, which goes from 0 (discriminative, `p(y|x)`) to 1 (generative, `p(x)`):

```
--p_x_weight α  --p_y_given_x_weight 1-α
```

When both weights are non-zero, the generative loss is rescaled by the ratio of the two losses' gradient norms, so both terms have a similar scale. Each run writes `params.txt`, `best_valid_ckpt.pt` (best validation accuracy), `last_ckpt.pt` and training curves to `--save_dir`. Pixel-space runs with `α > 0` also save `best_fid_model_ckpt.pt` (lowest FID).

**CIFAR-10**

```bash
python train_ebm.py --dataset cifar10 --data_root ./data/cifar10 \
  --p_x_weight 0.5 --p_y_given_x_weight 0.5 \
  --width 10 --depth 28 --latent_dim 640 \
  --optimizer adam --lr 1e-4 --scheduler cosine --warmup_iters 1000 \
  --decay_epochs 25 50 100 150 200 250 300 325 \
  --n_epochs 310 --batch_size 512 \
  --n_steps 20 --sgld_lr 1.0 --sgld_std 0.02 --sigma 0.07 \
  --dropout_rate 0.0 --label_smoothing 0.0 \
  --plot_uncond --seed 1 --save_dir ./runs/cifar10/0.5/1
```

**Gloss**

```bash
python train_ebm.py --dataset gloss --data_root ./data/gloss \
  --n_train 8000 --n_valid 1000 \
  --p_x_weight 0.5 --p_y_given_x_weight 0.5 \
  --width 10 --depth 28 --latent_dim 100 \
  --optimizer adam --lr 5e-5 --scheduler cosine --warmup_iters 1000 \
  --n_epochs 310 --batch_size 100 \
  --n_steps 20 --sgld_lr 1.0 --sgld_std 0.01 --sigma 0.07 --dropout_rate 0.05 \
  --plot_uncond --seed 1 --save_dir ./runs/gloss/0.5/1
```

For CIFAR-10 and Gloss we train for 250 epochs at `α = 0`, 260 for `0 < α < 0.5`, 310 for `0.5 ≤ α ≤ 0.8` and 350 for `α > 0.8`.

**ImageNet**

```bash
python train_ebm_imagenet.py --data_root /path/to/ILSVRC2012 \
  --p_x_weight 0.5 --p_y_given_x_weight 0.5 \
  --width 8 --depth 22 --latent_dim 25088 \
  --optimizer adam --lr 1e-4 --warmup_iters 1000 \
  --n_epochs 300 --batch_size 1600 \
  --n_steps 20 --plot_uncond --seed 1 --save_dir ./runs/imagenet/0.5/1
```

Images are encoded to `4 × 28 × 28` latents. `--latent_dim` must match the flattened Wide ResNet features: 25088 for `--width 8` and 31360 for `--width 10`. We trained with one large GPU; lower `--batch_size` if it does not fit in memory.

## Human-alignment benchmarks

The code for the six benchmarks can be found in their original repositories:

| Benchmark | JEMs trained on | Where to find it |
| --- | --- | --- |
| Gloss perception | Gloss | [Storrs et al., 2021](https://www.nature.com/articles/s41562-021-01097-6) |
| Similarity perception (BAPPS) | ImageNet | [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) |
| Response distribution (CIFAR-10H) | CIFAR-10 | [jcpeterson/cifar-10h](https://github.com/jcpeterson/cifar-10h) |
| Diagnostic features (ClickMe) | ImageNet | [serre-lab/Harmonization](https://github.com/serre-lab/Harmonization) |
| OOD generalization | ImageNet | [bethgelab/model-vs-human](https://github.com/bethgelab/model-vs-human) |
| Shape-texture bias (cue conflict) | ImageNet | [rgeirhos/texture-vs-shape](https://github.com/rgeirhos/texture-vs-shape) |

## Acknowledgements

This code is adapted from [JEM](https://github.com/wgrathwohl/JEM) (Grathwohl et al., 2020), released under the Apache 2.0 License.

## Citation

```bibtex
@article{changortega2026nottoogenerative,
  title   = {Not Too Generative, Not Too Discriminative: The Human Alignment Sweet Spot},
  author  = {Chang Ortega, Jorge and Le Lan, Bastien and Serre, Thomas and Boutin, Victor},
  journal = {arXiv preprint arXiv:2605.23819},
  year    = {2026}
}
```
