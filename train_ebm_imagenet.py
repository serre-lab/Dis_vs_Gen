# coding=utf-8
# Copyright 2019 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified from the original JEM code (https://github.com/wgrathwohl/JEM) for
# "Not Too Generative, Not Too Discriminative: The Human Alignment Sweet Spot".
#
# Latent-space JEM training on ImageNet: images are encoded with a frozen
# Stable Diffusion VAE and the energy model is trained on the latents.

import os
import sys
import json
import argparse

import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as tnnF
import torchvision.transforms as tr
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import wideresnet_vae
from plot_utils import plot_losses
from imagenet_dataset import ImageNetTrainDataset, ImageNetValDataset
from vae_kl import FrozenVAEWrapper


if not t.cuda.is_available():
    print("ERROR: CUDA is not available.")

t.backends.cudnn.deterministic = False
t.backends.cudnn.benchmark = True
t.backends.cudnn.enabled = True
t.set_float32_matmul_precision('high')


class F(nn.Module):
    def __init__(self, depth=28, width=2, norm=None, dropout_rate=0.0, n_classes=10, latent_dim=512, in_proj=8192):
        super(F, self).__init__()
        self.f = wideresnet_vae.Wide_ResNet(
            depth,
            width,
            norm=norm,
            dropout_rate=dropout_rate,
            latent_dim=latent_dim,
            in_proj=in_proj
        )
        self.energy_output = nn.Linear(self.f.last_dim, 1)
        self.class_output = nn.Linear(self.f.last_dim, n_classes)

    def forward(self, x, y=None):
        penult_z = self.f(x)
        return self.energy_output(penult_z).squeeze()

    def classify(self, x):
        penult_z = self.f(x)
        return self.class_output(penult_z).squeeze()


class CCF(F):
    def __init__(self, depth=28, width=2, norm=None, dropout_rate=0.0, n_classes=10, latent_dim=512, in_proj=8192):
        super(CCF, self).__init__(depth, width, norm=norm, dropout_rate=dropout_rate, n_classes=n_classes, latent_dim=latent_dim, in_proj=in_proj)

    def forward(self, x, y=None):
        logits = self.classify(x)
        if y is None:
            return logits.logsumexp(1)
        else:
            return t.gather(logits, 1, y[:, None])


def cycle(loader):
    while True:
        for data in loader:
            yield data


def grad_norm_from_loss(loss, params):
    """Average L2 grad norm over a list of params, without touching .grad."""
    grads = t.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    norms = [g.norm(2) for g in grads if g is not None]

    return t.stack(norms).mean()


def init_random(args, bs, device):
    return t.randn(bs, args.n_ch, args.latent_sz, args.latent_sz, device=device)


def get_model_and_buffer(args, device):
    model_cls = F if args.uncond else CCF
    in_proj = (31360 if args.width == 10 else 25088)
    f = model_cls(args.depth, args.width, args.norm, dropout_rate=args.dropout_rate, n_classes=args.n_classes,
                  latent_dim=args.latent_dim, in_proj=in_proj)
    if not args.uncond:
        assert args.buffer_size % args.n_classes == 0, "Buffer size must be divisible by args.n_classes"
    if args.load_path is None:
        # make replay buffer
        replay_buffer = init_random(args, args.buffer_size, device)
    else:
        print(f"loading model from {args.load_path}")
        ckpt_dict = t.load(args.load_path)
        f.load_state_dict(ckpt_dict["model_state_dict"])
        replay_buffer = ckpt_dict["replay_buffer"]
    f = f.to(device)
    return f, replay_buffer


def get_data(args):
    # ---------------------------
    # Transforms
    # ---------------------------
    transform_train = tr.Compose([
        tr.RandomResizedCrop(args.im_sz),
        tr.RandomHorizontalFlip(),
        tr.ToTensor(),
        tr.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    transform_test = tr.Compose([
        tr.Resize(256),
        tr.CenterCrop(args.im_sz),
        tr.ToTensor(),
        tr.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    # ---------------------------
    # ImageNet paths
    # ---------------------------
    train_dir = os.path.join(args.data_root, "train")
    val_dir = os.path.join(args.data_root, "val")
    val_map_path = args.val_map if args.val_map is not None else os.path.join(val_dir, "val_map.txt")

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"Missing train dir: {train_dir}")
    if not os.path.isdir(val_dir):
        raise FileNotFoundError(f"Missing val dir: {val_dir}")
    if not os.path.isfile(val_map_path):
        raise FileNotFoundError(f"Missing val map file: {val_map_path}")

    # ---------------------------
    # Datasets
    # ---------------------------
    dset_train = ImageNetTrainDataset(train_dir, transform=transform_train)
    dset_valid = ImageNetValDataset(val_dir, val_map_path, transform=transform_test)

    print(f"Size of dset_train: {len(dset_train)} samples")
    print(f"Size of dset_valid: {len(dset_valid)} samples")
    print(f"Number of train classes: {len(dset_train.classes)}")

    # ---------------------------
    # DataLoaders
    # ---------------------------
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=6,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    dload_train = DataLoader(dset_train, shuffle=True, **loader_kwargs)
    dload_valid = DataLoader(dset_valid, shuffle=False, **loader_kwargs)

    return dload_train, dload_valid


def get_sample_q(args, device):
    def sample_p_0(replay_buffer, bs, y=None):
        if len(replay_buffer) == 0:
            return init_random(args, bs, device), []
        buffer_size = len(replay_buffer) if y is None else len(replay_buffer) // args.n_classes
        inds = t.randint(0, buffer_size, (bs,))
        # if cond, convert inds to class conditional inds
        if y is not None:
            inds = y.cpu() * buffer_size + inds
            assert not args.uncond, "Can't drawn conditional samples without giving me y"
        buffer_samples = replay_buffer[inds]
        random_samples = init_random(args, bs, device)
        choose_random = t.rand(bs, device=device) < args.reinit_freq
        samples = buffer_samples.clone()
        samples[choose_random] = random_samples[choose_random]
        return samples, inds

    def sample_q(f, replay_buffer, y=None, n_steps=args.n_steps, retain=True):
        """this func takes in replay_buffer now so we have the option to sample from
        scratch (i.e. replay_buffer==[]).
        """
        f.eval()
        # get batch size
        bs = args.batch_size if y is None else y.size(0)
        # generate initial samples and buffer inds of those samples (if buffer is used)
        init_sample, buffer_inds = sample_p_0(replay_buffer, bs=bs, y=y)
        x_k = init_sample.clone().detach().requires_grad_(retain)
        # sgld
        for k in range(n_steps):
            current_lr = args.sgld_lr * (1 - k / n_steps)
            f_prime = t.autograd.grad(f(x_k, y=y).sum(), [x_k], retain_graph=retain)[0]
            x_k.data.add_(current_lr * f_prime)
            x_k.data.add_(args.sgld_std * t.randn_like(x_k))

        f.train()
        final_samples = x_k.detach()
        # update replay buffer
        if len(replay_buffer) > 0:
            replay_buffer[buffer_inds] = final_samples
        return final_samples

    return sample_q


def eval_classification(f, dload, device, vae_wrapper):
    total_loss = 0.0
    total_correct = 0.0
    total_n = 0

    with t.no_grad():
        for x_p_d, y_p_d in dload:
            x_p_d = x_p_d.to(device, non_blocking=True)
            y_p_d = y_p_d.to(device, non_blocking=True)

            z_p_d = vae_wrapper.encode(x_p_d, sample_posterior=False)
            with t.amp.autocast("cuda", dtype=t.bfloat16):
                logits = f.classify(z_p_d)
                loss = tnnF.cross_entropy(logits, y_p_d, reduction='sum')

            total_loss += loss.item()
            total_correct += (logits.argmax(dim=1) == y_p_d).float().sum().item()
            total_n += y_p_d.size(0)

    return total_correct / total_n, total_loss / total_n


def checkpoint(f, buffer, tag, args, device, epoch):
    f.cpu()
    ckpt_dict = {
        "model_state_dict": f.state_dict(),
        "replay_buffer": buffer,
        "epoch": epoch,
        "width": args.width,
        "depth": args.depth,
        "latent_dim": args.latent_dim
    }
    t.save(ckpt_dict, os.path.join(args.save_dir, tag))
    f.to(device)


def main(args):
    os.makedirs(args.save_dir, exist_ok=True)
    with open(os.path.join(args.save_dir, 'params.txt'), 'w') as f:
        json.dump(args.__dict__, f)
    if args.print_to_log:
        sys.stdout = open(os.path.join(args.save_dir, 'log.txt'), 'w')

    np.random.seed(args.seed)
    t.manual_seed(args.seed)
    if t.cuda.is_available():
        t.cuda.manual_seed_all(args.seed)

    # gradient scaler for mixed precision
    scaler = t.cuda.amp.GradScaler() if t.cuda.is_available() else None

    # datasets
    dload_train, dload_valid = get_data(args)

    device = t.device('cuda' if t.cuda.is_available() else 'cpu')

    # frozen VAE: the energy model works on its latents (SD-VAE downsamples by 8)
    vae_wrapper = FrozenVAEWrapper(device=device, dtype=t.float16, use_tiling=False)
    vae_wrapper.eval()
    args.n_ch = vae_wrapper.latent_channels
    args.latent_sz = args.im_sz // 8

    sample_q = get_sample_q(args, device)
    f, replay_buffer = get_model_and_buffer(args, device)
    f = t.compile(f)

    # optimizer
    params = f.class_output.parameters() if args.clf_only else f.parameters()
    if args.optimizer == "adam":
        optim = t.optim.Adam(params, lr=args.lr, betas=[.9, .999], weight_decay=args.weight_decay)
    elif args.optimizer == "sgd":
        optim = t.optim.SGD(params, lr=args.lr, momentum=.9, weight_decay=args.weight_decay)
    else:
        optim = t.optim.AdamW(params, lr=args.lr, betas=[.9, .999], weight_decay=args.weight_decay)

    best_valid_acc = 0.0
    cur_iter = 0
    losses_arrays = {
        'p_x_loss': [],
        'p_y_given_x_loss': [],
        'p_x_y_loss': [],
        'acc': [],
    }

    # gradient balancing between p(x) and p(y|x)
    grad_params = [p for p in f.parameters() if p.requires_grad]
    grad_eps = 1e-8

    scheduler = None
    if args.scheduler == "cosine":
        scheduler = t.optim.lr_scheduler.CosineAnnealingWarmRestarts(optim, T_0=10, T_mult=2, eta_min=1e-5)

    for epoch in range(args.n_epochs):
        if (args.scheduler != "cosine") and (epoch in args.decay_epochs):
            for param_group in optim.param_groups:
                new_lr = param_group['lr'] * args.decay_rate
                param_group['lr'] = new_lr
            args.sgld_lr *= args.sgld_decay_rate
            print("Decaying lr to {}".format(new_lr))
            print("Decaying sgld_lr to {}".format(args.sgld_lr))

        for i, (x, y_lab) in tqdm(enumerate(dload_train)):
            if cur_iter <= args.warmup_iters:
                lr = args.lr * cur_iter / float(args.warmup_iters)
                for param_group in optim.param_groups:
                    param_group['lr'] = lr

            x = x.to(device, non_blocking=True)
            y_lab = y_lab.to(device, non_blocking=True)

            # the same batch is used for p(x) and p(y|x)
            with t.no_grad():
                z_p_d = vae_wrapper.encode(x, sample_posterior=args.sample_posterior)
                z_lab = z_p_d

            L = 0.
            l_p_x = 0
            l_p_y_given_x = 0
            l_p_x_y = 0

            # ----- P(x) term -----
            if args.p_x_weight > 0:
                with t.cuda.amp.autocast(dtype=t.bfloat16):
                    if args.class_cond_p_x_sample:
                        assert not args.uncond, "can only draw class-conditional samples if EBM is class-cond"
                        y_q = t.randint(0, args.n_classes, (x.size(0),), device=device)
                        z_q = sample_q(f, replay_buffer, y=y_q)
                    else:
                        z_q = sample_q(f, replay_buffer)

                    fp_all = f(z_p_d)
                    fq_all = f(z_q)

                fp = fp_all.mean()
                fq = fq_all.mean()
                l_p_x = -(fp - fq)

            # ----- P(y|x) term -----
            if args.p_y_given_x_weight > 0:
                with t.cuda.amp.autocast(dtype=t.bfloat16):
                    logits = f.classify(z_lab)
                    l_p_y_given_x = nn.CrossEntropyLoss()(logits, y_lab)

            # ----- P(x,y) term -----
            if args.p_x_y_weight > 0:
                assert not args.uncond, "this objective can only be trained for class-conditional EBM"
                z_q_lab = sample_q(f, replay_buffer, y=y_lab)
                fp_xy = f(z_lab, y_lab).mean()
                fq_xy = f(z_q_lab, y_lab).mean()
                l_p_x_y = -(fp_xy - fq_xy)

                if cur_iter % args.print_every == 0:
                    losses_arrays["p_x_y_loss"].append(l_p_x_y.item())
                    print('P(x, y) | {}:{:>d} f(x_p_d)={:>14.9f} f(x_q)={:>14.9f} d={:>14.9f}'.format(
                        epoch, i, fp_xy, fq_xy, fp_xy - fq_xy))

            # ----- Gradient-based balancing between p(x) and p(y|x) -----
            if (args.p_x_weight > 0) and (args.p_y_given_x_weight > 0):
                g_p_x = grad_norm_from_loss(l_p_x, grad_params).detach()
                g_p_yx = grad_norm_from_loss(l_p_y_given_x, grad_params).detach()
                correction = g_p_yx / (g_p_x + grad_eps)
                L = args.p_x_weight * correction * l_p_x + args.p_y_given_x_weight * l_p_y_given_x

            elif args.p_x_weight > 0:
                # only generative objective
                L = args.p_x_weight * l_p_x

            elif args.p_y_given_x_weight > 0:
                # only discriminative objective
                L = args.p_y_given_x_weight * l_p_y_given_x

            if (not t.isfinite(L)) or (L.abs().item() > 1e7):
                print(f"Skipping bad batch at epoch={epoch}, iter={i}, L={L.item()}")
                optim.zero_grad(set_to_none=True)
                continue

            optim.zero_grad()
            if scaler is not None:
                scaler.scale(L).backward()
                scaler.step(optim)
                scaler.update()
            else:
                L.backward()
                optim.step()

            cur_iter += 1

        if epoch % args.ckpt_every == 0:
            checkpoint(f, replay_buffer, f'ckpt_{epoch}.pt', args, device, epoch)

        if epoch % args.eval_every == 0:
            f.eval()
            print(f"Iteration {cur_iter}: Total Loss = {L.item():.6f}, l_p_x = {l_p_x:.6f}, "
                  f"l_p_y_given_x = {l_p_y_given_x:.6f}, l_p_x_y = {l_p_x_y:.6f}")

            if args.p_x_weight > 0:
                with t.cuda.amp.autocast(dtype=t.bfloat16):
                    if args.plot_uncond:
                        if args.class_cond_p_x_sample:
                            assert not args.uncond, "can only draw class-conditional samples if EBM is class-cond"
                            y_q = t.randint(0, args.n_classes, (args.batch_size,)).to(device)
                            z_q = sample_q(f, replay_buffer, y=y_q)
                        else:
                            z_q = sample_q(f, replay_buffer)

                    fp = f(z_p_d).mean().detach()
                    fq = f(z_q).mean().detach()

                losses_arrays["p_x_loss"].append(l_p_x.item())
                print('P(x) | {}:{:>d} f(x_p_d)={:>14.9f} f(x_q)={:>14.9f} d={:>14.9f}'.format(
                    epoch, i, fp.item(), fq.item(), fp.item() - fq.item()))

            if args.p_y_given_x_weight > 0:
                correct, loss = eval_classification(f, dload_valid, device, vae_wrapper)
                losses_arrays["p_y_given_x_loss"].append(loss)
                losses_arrays["acc"].append(correct)
                print("Epoch {}: Valid Loss {}, Valid Acc {}".format(epoch, loss, correct))
                if correct > best_valid_acc:
                    best_valid_acc = correct
                    print("Best Valid Acc!: {}".format(correct))
                    checkpoint(f, replay_buffer, "best_valid_ckpt.pt", args, device, epoch)

            f.train()
            plot_losses(losses_arrays, args.save_dir)

        checkpoint(f, replay_buffer, "last_ckpt.pt", args, device, epoch)
        if scheduler is not None:
            scheduler.step()
            print(f"Cosine LR stepped -> lr = {optim.param_groups[0]['lr']:.8f}")
        t.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Energy Based Models")
    parser.add_argument("--data_root", type=str, default="./data/imagenet",
                        help="ImageNet root containing train/ (one folder per class) and val/")
    parser.add_argument("--val_map", type=str, default=None,
                        help="file with '<val image filename> <class index>' per line (default: <data_root>/val/val_map.txt)")
    parser.add_argument("--im_sz", type=int, default=224, help="image size before VAE encoding")
    parser.add_argument("--n_classes", type=int, default=1000)
    # optimization
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--decay_epochs", nargs="+", type=int, default=[25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 300, 325],
                        help="decay learning rate by decay_rate at these epochs (only without the cosine scheduler)")
    parser.add_argument("--decay_rate", type=float, default=.9,
                        help="learning rate decay multiplier")
    parser.add_argument("--sgld_decay_rate", type=float, default=.9,
                        help="sgld step size decay multiplier")
    parser.add_argument("--clf_only", action="store_true", help="If set, then only train the classifier")
    parser.add_argument("--optimizer", choices=["adam", "sgd", "adamw"], default="adamw")
    parser.add_argument("--scheduler", choices=["none", "cosine"], default="cosine")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_epochs", type=int, default=150)
    parser.add_argument("--warmup_iters", type=int, default=-1,
                        help="number of iters to linearly increase learning rate, if -1 then no warmmup")
    # loss weighting
    parser.add_argument("--p_x_weight", type=float, default=1.)
    parser.add_argument("--p_y_given_x_weight", type=float, default=1.)
    parser.add_argument("--p_x_y_weight", type=float, default=0.)
    # regularization
    parser.add_argument("--dropout_rate", type=float, default=0.0)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    # network
    parser.add_argument("--norm", type=str, default=None, choices=[None, "norm", "batch", "instance", "layer", "act"],
                        help="norm to add to weights, none works fine")
    parser.add_argument("--width", type=int, default=10, help="WRN width parameter")
    parser.add_argument("--depth", type=int, default=28, help="WRN depth parameter")
    parser.add_argument("--latent_dim", type=int, default=1000)
    # EBM specific
    parser.add_argument("--n_steps", type=int, default=30,
                        help="number of steps of SGLD per iteration, 100 works for short-run, 20 works for PCD")
    parser.add_argument("--uncond", action="store_true", help="If set, then the EBM is unconditional")
    parser.add_argument("--class_cond_p_x_sample", action="store_true",
                        help="If set we sample from p(y)p(x|y), othewise sample from p(x),"
                             "Sample quality higher if set, but classification accuracy better if not.")
    parser.add_argument("--buffer_size", type=int, default=10000)
    parser.add_argument("--reinit_freq", type=float, default=.05)
    parser.add_argument("--sgld_lr", type=float, default=0.8)
    parser.add_argument("--sgld_std", type=float, default=1e-3)
    parser.add_argument("--sample_posterior", action="store_true",
                        help="If set, sample the VAE posterior instead of using its mean")
    # logging + evaluation
    parser.add_argument("--save_dir", type=str, default='./experiment')
    parser.add_argument("--ckpt_every", type=int, default=1000, help="Epochs between checkpoint save")
    parser.add_argument("--eval_every", type=int, default=1, help="Epochs between evaluation")
    parser.add_argument("--print_every", type=int, default=100, help="Iterations between print")
    parser.add_argument("--load_path", type=str, default=None)
    parser.add_argument("--print_to_log", action="store_true", help="If true, directs std-out to log file")
    parser.add_argument("--plot_uncond", action="store_true", help="If set, draw fresh samples at each evaluation")
    parser.add_argument("--seed", type=int, default=1)

    args = parser.parse_args()
    main(args)
