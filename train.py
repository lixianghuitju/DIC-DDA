# Copyright (c) 2021-2022, InterDigital Communications, Inc
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted (subject to the limitations in the disclaimer
# below) provided that the following conditions are met:

# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# * Neither the name of InterDigital Communications, Inc nor the names of its
#   contributors may be used to endorse or promote products derived from this
#   software without specific prior written permission.

# NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
# THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
# CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT
# NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
# OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
# OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
# ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import argparse
import random
import shutil
import sys
import numpy as np
import os

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data import DataLoader
from torchvision import transforms
from pytorch_msssim import ms_ssim
from PIL import Image
import matplotlib.pyplot as plt
from einops import rearrange
from compressai.ops import compute_padding
from compressai.datasets import ImageFolder
from compressai.optimizers import net_aux_optimizer
from compressai.zoo import image_models
from compressai.models import Cheng2020Anchor
from datasets.PairKitti import PairKitti
from datasets.PairKitti_shift import PairKitti_shift
# from datasets.PairKitti_randomcrop import PairKitti
from datasets_city.PairCityscape import PairCityscape
from datasets_city.LDMIC_city import StereoImageDataset
from model.Final_structure import Highfreqguide_DSC
from model.CKBD_origin import CheckerboardAutogressive
from model.INR.function_representation import FourierFeatures
from rate_distortion import RateDistortionLoss
import wandb
# Set your WandB credentials via environment variables before running, e.g.:
#   export WANDB_API_KEY="your-own-key"
# Do NOT hard-code API keys in source files that are pushed to GitHub.

torch.autograd.set_detect_anomaly = True
class AverageMeter:
    """Compute running average."""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class CustomDataParallel(nn.DataParallel):
    """Custom DataParallel to access the module methods."""

    def __getattr__(self, key):
        try:
            return super().__getattr__(key)
        except AttributeError:
            return getattr(self.module, key)


def configure_optimizers(net, args):
    """Separate parameters for the main optimizer and the auxiliary optimizer.
    Return two optimizers"""
    conf = {
        "net": {"type": "Adam", "lr": args.learning_rate},
        "aux": {"type": "Adam", "lr": args.aux_learning_rate},
    }
    optimizer = net_aux_optimizer(net, conf)
    return optimizer["net"], optimizer["aux"]


def train_one_epoch(
    model, criterion, train_dataloader, optimizer, aux_optimizer, epoch, clip_max_norm, args,
):
    model.train()
    device = next(model.parameters()).device

    for i, d in enumerate(train_dataloader):
        img, cor_img = d
        if isinstance(img, list):
            index = round((len(q)-1)*random.random())
            q = q[index][0]
            img = img[index]
            cor_img = cor_img[index]
        img = img.cuda().float()
        cor_img = cor_img.cuda().float()

        optimizer.zero_grad()
        aux_optimizer.zero_grad()
        out_net = model(img, cor_img)
        out_criterion = criterion(out_net, img)
        out_criterion["loss"].backward()
        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
        optimizer.step()

        aux_loss = model.aux_loss()
        aux_loss.backward()
        aux_optimizer.step()
        wandb.log({"train": {"loss": out_criterion["loss"].item(), args.metric: out_criterion["ms_ssim_loss"].item() if args.metric == "ms-ssim" else out_criterion["mse_loss"].item(),
                              "bpp_loss": out_criterion["bpp_loss"].item(), "aux loss":aux_loss.item()}, 
                    })
        if i % 100 == 0:
            print(
                f"Train epoch {epoch}: ["
                f"{i*len(img)}/{len(train_dataloader.dataset)}"
                f" ({100. * i / len(train_dataloader):.0f}%)]"
                f'\tLoss: {out_criterion["loss"].item():.5f} |')
            print(
                f'\tMSSSIM loss: {out_criterion["ms_ssim_loss"].item():.5f} |' if args.metric == "ms-ssim" else f'\tMSE loss: {out_criterion["mse_loss"].item():.5f} |'
                f'\tBpp loss: {out_criterion["bpp_loss"].item():.5f} |'
                f"\tAux loss: {aux_loss.item():.2f}"
            )

def save_image(x_recon, x, path, name):
    img_recon = np.clip((x_recon * 255).squeeze().cpu().numpy(), 0, 255)
    img = np.clip((x * 255).squeeze().cpu().numpy(), 0, 255)
    img_recon = np.transpose(img_recon, (1, 2, 0)).astype('uint8')
    img = np.transpose(img, (1, 2, 0)).astype('uint8')
    img_final = Image.fromarray(np.concatenate((img, img_recon), axis=1), 'RGB')
    if not os.path.exists(path):
        os.makedirs(path)
    img_final.save(os.path.join(path, name + '.png'))



def test_epoch(epoch, test_dataloader, model, criterion, args):
    model.eval()
    device = next(model.parameters()).device

    loss = AverageMeter()
    bpp_loss = AverageMeter()
    mse_loss = AverageMeter()
    aux_loss = AverageMeter()
    msssim = AverageMeter()
    i = 0
    for d in test_dataloader:
        img, cor_img = d
        if isinstance(img, list):
            index = round((len(q)-1)*random.random())
            q = q[index][0]
            img = img[index]
            cor_img = cor_img[index]
        img = img.cuda().float()
        cor_img = cor_img.cuda().float()
        h,w = img.size(2),img.size(3)
        pad, unpad = compute_padding(h, w, min_div=2**6)  # pad to allow 6 strides of 2
        img = F.pad(img, pad, mode="constant", value=0)
        cor_img = F.pad(cor_img, pad, mode="constant", value=0)
        with torch.no_grad():
            out_net = model(img, cor_img)
            out_net["x_hat"] = F.pad(out_net["x_hat"],unpad)
            img = F.pad(img,unpad)

            out_criterion = criterion(out_net, img)

            aux_loss.update(model.aux_loss())
            bpp_loss.update(out_criterion["bpp_loss"].item())
            loss.update(out_criterion["loss"].item())
            # mse_loss.update(out_criterion["mse_loss"].item())
            msssim.update(out_criterion["ms_ssim_loss"].item()) if args.metric == "ms-ssim" else mse_loss.update(out_criterion["mse_loss"].item())
            
    wandb.log({"test": {"loss": loss.avg, args.metric: msssim.avg if args.metric == "ms-ssim" else mse_loss.avg,
                              "bpp_loss": bpp_loss.avg, "aux loss":aux_loss.avg}, 
                    })
    print(
        f"Test epoch {epoch}: Average losses:"
        f"\tLoss: {loss.avg:.3f} |"
        f"\tBpp loss: {bpp_loss.avg:.5f} |"
    )
    print(
        f"\tMS-SSIM : {msssim.avg:.5f} |" if args.metric == "ms-ssim" else f"\tMSE : {mse_loss.avg:.5f} |"
        f"\tAux loss: {aux_loss.avg:.5f}\n"
    )

    return loss.avg


def save_checkpoint(state, is_best, filename="checkpoint.pth.tar"):
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, filename+"checkpoint_best_loss.pth.tar")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Example training script.")
    parser.add_argument(
        "-m",
        "--model",
        default="DIC-DDA",
        choices=image_models.keys(),
        help="Model architecture (default: %(default)s)",
    )
    parser.add_argument(
        "-d", "--dataset", type=str, required=True, help="Training dataset"
    )
    parser.add_argument(
        "-e",
        "--epochs",
        default=100,
        type=int,
        help="Number of epochs (default: %(default)s)",
    )
    parser.add_argument(
        "-lr",
        "--learning-rate",
        default=1e-4,
        type=float,
        help="Learning rate (default: %(default)s)",
    )
    parser.add_argument(
        "-data",
        "--data_type",
        default=0,
        type=int,
        help="choose data for train: %(default)s)",
    )
    parser.add_argument(
        "-task",
        "--task_choose",
        default=0,
        type=int,
        help="choose train or test: %(default)s)",
    )
    parser.add_argument(
        "-n",
        "--num-workers",
        type=int,
        default=6,
        help="Dataloaders threads (default: %(default)s)",
    )
    parser.add_argument("--metric", default="mse", type=str, help="metric that used for training")
    parser.add_argument(
        "--lambda",
        dest="lmbda",
        type=float,
        default=8,
        help="Bit-rate distortion parameter (default: %(default)s)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=4, help="Batch size (default: %(default)s)"
    )
    parser.add_argument(
        "--test-batch-size",
        type=int,
        default=4,
        help="Test batch size (default: %(default)s)",
    )
    parser.add_argument(
        "--aux-learning-rate",
        type=float,
        default=1e-3,
        help="Auxiliary loss learning rate (default: %(default)s)",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=2,
        default=(256, 256),
        help="Size of the patches to be cropped (default: %(default)s)",
    )
    parser.add_argument("--cuda", action="store_true", help="Use cuda")
    parser.add_argument(
        "--save", action="store_true", default=True, help="Save model to disk"
    )
    parser.add_argument("--seed", type=int, default=527,help="Set random seed for reproducibility")
    parser.add_argument(
        "--clip_max_norm",
        default=1.0,
        type=float,
        help="gradient clipping max norm (default: %(default)s",
    )
    parser.add_argument("--checkpoint",type=str, help="Path to a checkpoint")
    parser.add_argument("--shift", type=int, default=0, help="shift of data.")
    args = parser.parse_args(argv)
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def main(argv):
    args = parse_args(argv)
    if args.seed is not None:
        set_seed(args.seed)

    if args.data_type == 0:
        print("using KITTI stereo")
        stereo = 'KITTI_Stereo'
        train_dataset = PairKitti(path=args.dataset, set_type='train', stereo=stereo, resize=[128,256])
        val_dataset = PairKitti(path=args.dataset, set_type='val', stereo=stereo, resize=[128,256])
    elif args.data_type == 1:
        print("using cityscapes")
        train_dataset = PairCityscape(path = args.dataset, set_type="train", resize=[128,256])
        val_dataset = PairCityscape(path=args.dataset, set_type="val", resize=[128,256])
    elif args.data_type == 2:
        print("using LDMIC edition cityscapes")
        train_dataset = StereoImageDataset(ds_type='train', ds_name='cityscapes', root=args.dataset)
        val_dataset = StereoImageDataset(ds_type='val', ds_name='cityscapes', root=args.dataset)
    elif args.data_type == 3:
        print("using KITTI_Stereo_shift")
        stereo = 'KITTI_Stereo'
        train_dataset = PairKitti_shift(path=args.dataset, set_type='train', stereo=stereo, resize=[128,256], shift=args.shift)
        val_dataset = PairKitti_shift(path=args.dataset, set_type='val', stereo=stereo, resize=[128,256],shift=args.shift)
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"

    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=(device == "cuda"),
    )
    test_dataloader = DataLoader(
        val_dataset,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=(device == "cuda"),
    )

    net = Highfreqguide_DSC()

    net = net.to(device)
        
    optimizer, aux_optimizer = configure_optimizers(net, args)
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.epochs*0.8, gamma=0.1)
    criterion = RateDistortionLoss(lmbda=args.lmbda,metric=args.metric)
    last_epoch = 0

    if args.checkpoint:  # load from previous checkpoint
        print("Loading", args.checkpoint)
        checkpoint = torch.load(args.checkpoint, map_location=device)
        last_epoch = checkpoint["epoch"] + 1
        net.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        optimizer.param_groups[0]['lr']=args.learning_rate
        aux_optimizer.load_state_dict(checkpoint["aux_optimizer"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])


    best_loss = float("inf")
    if args.data_type == 0:
        dataset_name = 'KITTI_Stereo'
    elif args.data_type == 1:
        dataset_name = 'Cityscapes'
    elif args.data_type == 2:
        dataset_name = 'LDMIC modified Cityscapes'
    elif args.data_type == 3:
        dataset_name = 'KITTI_Stereo'

    project_name = 'DIC-DDA_Final_structure_shift_' + dataset_name
    display_name = "{}_{}_lmbda{}_shift{}".format("Final_structure_shift", args.metric, args.lmbda, args.shift)
    tags = "lmbda{}_shift{}".format(args.lmbda, args.shift)
    wandb.init(project=project_name, name=display_name, tags=[tags],) #notes="lmbda{}".format(args.lmbda))
    wandb.watch_called = False  # Re-run the model without restarting the runtime, unnecessary after our next release
    wandb.config.update(args) # config is a variable that holds and saves hyper parameters and inputs

    for epoch in range(last_epoch, args.epochs):
        print(f"Learning rate: {optimizer.param_groups[0]['lr']}")

        train_one_epoch(
            net,
            criterion,
            train_dataloader,
            optimizer,
            aux_optimizer,
            epoch,
            args.clip_max_norm,
            args,
        )
        if epoch<args.epochs*0.8:
            if epoch % 10 == 0:
                loss = test_epoch(epoch, test_dataloader, net, criterion, args,)
            lr_scheduler.step()
            if epoch % 10 == 0:
                is_best = loss < best_loss
                best_loss = min(loss, best_loss)

                if args.save:
                    save_checkpoint(
                        {
                            "epoch": epoch,
                            "state_dict": net.state_dict(),
                            "loss": loss,
                            "optimizer": optimizer.state_dict(),
                            "aux_optimizer": aux_optimizer.state_dict(),
                            "lr_scheduler": lr_scheduler.state_dict(),
                            "best_loss":best_loss,
                        },
                        is_best,
                        project_name + display_name,
                    )
        elif epoch>=args.epochs*0.8:
            loss = test_epoch(epoch, test_dataloader, net, criterion, args)
            lr_scheduler.step()

            is_best = loss < best_loss
            best_loss = min(loss, best_loss)

            if args.save:
                save_checkpoint(
                    {
                        "epoch": epoch,
                        "state_dict": net.state_dict(),
                        "loss": loss,
                        "optimizer": optimizer.state_dict(),
                        "aux_optimizer": aux_optimizer.state_dict(),
                        "lr_scheduler": lr_scheduler.state_dict(),
                        "best_loss":best_loss,
                    },
                    is_best,
                    project_name + display_name,
                )
        else:
            continue


if __name__ == "__main__":
    main(sys.argv[1:])
