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
"""
Evaluate an end-to-end compression model on an image dataset.
"""
import argparse
import json
import math
import sys
import time

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from pytorch_msssim import ms_ssim
from torchvision import transforms

import compressai

from compressai.ops import compute_padding
from compressai.zoo import image_models as pretrained_models
from compressai.zoo.image import model_architectures as architectures
from torch.utils.data import DataLoader
from model.Final_structure import Highfreqguide_DSC
from model.CKBD_origin import CheckerboardAutogressive
from compressai.models import Cheng2020Anchor
# from datasets.PairKitti_randomcrop import PairKitti
from datasets.PairKitti_shift import PairKitti_shift
from datasets.PairKitti import PairKitti
from datasets.PairKitti_noise import PairKitti_noise
from datasets_city.PairCityscape import PairCityscape
from datasets_city.LDMIC_city import StereoImageDataset
from datasets_city.LDMIC_city_one import StereoImageDataset_one
from kodak_dataset import Kodak24
import os
torch.backends.cudnn.deterministic = True
torch.set_num_threads(1)

# from torchvision.datasets.folder
IMG_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".ppm",
    ".bmp",
    ".pgm",
    ".tif",
    ".tiff",
    ".webp",
)


def collect_images(rootpath: str) -> List[str]:
    image_files = []

    for ext in IMG_EXTENSIONS:
        image_files.extend(Path(rootpath).rglob(f"*{ext}"))
    return sorted(image_files)


def psnr(a: torch.Tensor, b: torch.Tensor, max_val: int = 255) -> float:
    return 20 * math.log10(max_val) - 10 * torch.log10((a - b).pow(2).mean())


def compute_metrics(
    org: torch.Tensor, rec: torch.Tensor, max_val: int = 255
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    org = (org * max_val).clamp(0, max_val).round()
    rec = (rec * max_val).clamp(0, max_val).round()
    metrics["psnr"] = psnr(org, rec).item()
    metrics["ms-ssim"] = ms_ssim(org, rec, data_range=max_val,win_size=7).item()
    return metrics


def read_image(filepath: str) -> torch.Tensor:
    assert filepath.is_file()
    img = Image.open(filepath).convert("RGB")
    img = transforms.functional.center_crop(img, (370, 740))
    # Resize
    img = transforms.functional.resize(img, (128,256))
    return transforms.ToTensor()(img)


@torch.no_grad()
def inference(model, x, cor_x=None, cor_x_depth=None):
    x = x.unsqueeze(0)
    
    if cor_x != None:
        cor_x = cor_x.unsqueeze(0)
    h, w = x.size(2), x.size(3)
    pad, unpad = compute_padding(h, w, min_div=2**6)  # pad to allow 6 strides of 2

    x_padded = F.pad(x, pad, mode="constant", value=0)
    if cor_x != None:
        cor_x_padded = F.pad(cor_x, pad, mode='constant', value=0)
    start = time.time()
    # lxh add test for variation bitrate
    # lambda_coef = torch.tensor([30.]).cuda()
    out_enc = model.compress(x_padded)
    # lxh end
    enc_time = time.time() - start

    start = time.time()
    if cor_x != None:
        if cor_x_depth != None:
            out_dec = model.decompress(out_enc["strings"], out_enc["shape"], cor_x_padded, cor_x_depth)#, out_enc["mask"])
        else:    
            out_dec = model.decompress(out_enc["strings"], out_enc["shape"], cor_x_padded)
    else:
        out_dec = model.decompress(out_enc["strings"], out_enc["shape"])
    dec_time = time.time() - start

    out_dec["x_hat"] = F.pad(out_dec["x_hat"], unpad)

    # input images are 8bit RGB for now
    metrics = compute_metrics(x, out_dec["x_hat"], 255)
    num_pixels = x.size(0) * x.size(2) * x.size(3)
    bpp = sum(len(s[0]) for s in out_enc["strings"]) * 8.0 / num_pixels

    return {
        "psnr": metrics["psnr"],
        "ms-ssim": metrics["ms-ssim"],
        "bpp": bpp,
        "encoding_time": enc_time,
        "decoding_time": dec_time,
    }


@torch.no_grad()
def inference_entropy_estimation(model, x, cor_x=None, q=None):
    x = x.unsqueeze(0)
    if cor_x != None:
        cor_x = cor_x.unsqueeze(0)
    h, w = x.size(2), x.size(3)
    pad, unpad = compute_padding(h, w, min_div=2**6)  # pad to allow 6 strides of 2
    x_padded = F.pad(x, pad, mode="constant", value=0)
    if cor_x != None:
        cor_x_padded = F.pad(cor_x, pad, mode="constant", value=0)
    start = time.time()
    if cor_x != None:
        if q != None:
            out_net = model.forward(x_padded, cor_x_padded, q)
        else:
            out_net = model.forward(x_padded, cor_x_padded)
    else:
        out_net = model.forward(x_padded)
    
    elapsed_time = time.time() - start
    out_net["x_hat"] = F.pad(out_net["x_hat"], unpad)
    try:
        out_net["cor_x_rec"] = F.pad(out_net["cor_x_rec"], unpad)
    except:
        0
        # print("single image calculated in loss")
    # input images are 8bit RGB for now
    metrics = compute_metrics(x, out_net["x_hat"], 255)
    try:
        metrics_cor = compute_metrics(cor_x, out_net["cor_x_rec"],255)
    except:
        0
        # print("single metric")
    num_pixels = x.size(0) * x.size(2) * x.size(3)
    bpp = sum(
        (torch.log(likelihoods).sum() / (-math.log(2) * num_pixels))
        for likelihoods in out_net["likelihoods"].values()
    )

    try:return {
        "psnr": metrics["psnr"],
        "ms-ssim": metrics["ms-ssim"],
        "psnr_cor": metrics_cor["psnr"],
        "ms-ssim_cor": metrics_cor["ms-ssim"],
        "bpp": bpp.item(),
        "encoding_time": elapsed_time / 2.0,  # broad estimation
        "decoding_time": elapsed_time / 2.0,
    }
    except:return {
        "psnr": metrics["psnr"],
        "ms-ssim": metrics["ms-ssim"],
        "bpp": bpp.item(),
        "encoding_time_elapse": elapsed_time / 2.0,  # broad estimation
        "decoding_time_elapse": elapsed_time / 2.0,
        "encoding_time": out_net["encode_time"],
        "decoding_time": out_net["decode_time"]
    }


def load_pretrained(model: str, metric: str, quality: int) -> nn.Module:
    return pretrained_models[model](
        quality=quality, metric=metric, pretrained=True, progress=False
    ).eval()


def load_checkpoint(origin_net,arch: str, no_update: bool, checkpoint_path: str) -> nn.Module:
    # update model if need be
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint
    # compatibility with 'not updated yet' trained nets
    for key in ["network", "state_dict", "model_state_dict"]:
        if key in checkpoint:
            state_dict = checkpoint[key]
    if origin_net == 0:
        # model_cls = Highfreqguide()
        print("no choose modified mode")
    elif origin_net == 1:
        # model_cls = CheckerboardAutogressive()
        model_cls = Cheng2020Anchor()
        print("choose origin model")
    elif origin_net == 3:
        model_cls = CheckerboardAutogressive()
        print("choose 1chunk ckbd model")
    else:
        model_cls = Highfreqguide_DSC()
        print("choose DCS modified model")
    net = model_cls.from_state_dict(state_dict)
    if not no_update:
        net.update(force=True)
    return net.eval()


def eval_model(
    model: nn.Module,
    outputdir: Path,
    inputdir: Path,
    entropy_estimation: bool = False,
    trained_net: str = "",
    description: str = "",
    dataloader = None,
    filepaths = None,
    **args: Any,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    metrics = defaultdict(float)
    if dataloader != None:
        encode_time = []
        decode_time = []
        for i, data in enumerate(dataloader):
            x, cor_x = data
            x=x.to(device).squeeze(0)
            cor_x = cor_x.to(device).squeeze(0)
            if not entropy_estimation:
                if args["half"]:
                    model = model.half()
                    x = x.half()
                    cor_x = cor_x.half()
                rv = inference(model, x, cor_x)
            else:
                rv = inference_entropy_estimation(model, x, cor_x)
            for k, v in rv.items():
                metrics[k] += v
            if args["per_image"]:
                if not Path(outputdir).is_dir():
                    raise FileNotFoundError("Please specify output directory")

                output_subdir = Path(outputdir) / Path(filepath).parent.relative_to(
                    inputdir
                )
                output_subdir.mkdir(parents=True, exist_ok=True)
                image_metrics_path = output_subdir / f"{filepath.stem}-{trained_net}.json"
                with image_metrics_path.open("wb") as f:
                    output = {
                        "source": filepath.stem,
                        "name": args["architecture"],
                        "description": f"Inference ({description})",
                        "results": rv,
                    }
                    f.write(json.dumps(output, indent=2).encode())

        for k, v in metrics.items():
            metrics[k] = v / len(dataloader)
        return metrics
    else:
        for filepath in filepaths:
            x = read_image(filepath).to(device)
            if not entropy_estimation:
                if args["half"]:
                    model = model.half()
                    x = x.half()
                rv = inference(model, x)
            else:
                rv = inference_entropy_estimation(model, x)
            for k, v in rv.items():
                metrics[k] += v
            if args["per_image"]:
                if not Path(outputdir).is_dir():
                    raise FileNotFoundError("Please specify output directory")

                output_subdir = Path(outputdir) / Path(filepath).parent.relative_to(
                    inputdir
                )
                output_subdir.mkdir(parents=True, exist_ok=True)
                image_metrics_path = output_subdir / f"{filepath.stem}-{trained_net}.json"
                with image_metrics_path.open("wb") as f:
                    output = {
                        "source": filepath.stem,
                        "name": args["architecture"],
                        "description": f"Inference ({description})",
                        "results": rv,
                    }
                    f.write(json.dumps(output, indent=2).encode())

        for k, v in metrics.items():
            metrics[k] = v / len(filepaths)
        return metrics


def setup_args():
    # Common options.
    parent_parser = argparse.ArgumentParser(add_help=False)
    parent_parser.add_argument("dataset", type=str, help="dataset path")
    parent_parser.add_argument("-origin","--origin_net", type=int, help="choose mode")
    parent_parser.add_argument(
        "-a",
        "--architecture",
        type=str,
        choices=pretrained_models.keys(),
        help="model architecture",
        required=False,
    )
    parent_parser.add_argument(
        "-c",
        "--entropy-coder",
        choices=compressai.available_entropy_coders(),
        default=compressai.available_entropy_coders()[0],
        help="entropy coder (default: %(default)s)",
    )
    parent_parser.add_argument(
        "--cuda",
        action="store_true",
        help="enable CUDA",
    )
    parent_parser.add_argument(
        "--data",
        type=int,
        default=0,
        help="use what dataset to test",
    )
    parent_parser.add_argument(
        "--shift",
        type=int,
        default=0,
        help="use what dataset to test",
    )
    parent_parser.add_argument(
        "--half",
        action="store_true",
        help="convert model to half floating point (fp16)",
    )
    parent_parser.add_argument(
        "--entropy-estimation",
        action="store_true",
        help="use evaluated entropy estimation (no entropy coding)",
    )
    parent_parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="verbose mode",
    )
    parent_parser.add_argument(
        "-m",
        "--metric",
        type=str,
        choices=["mse", "ms-ssim"],
        default="mse",
        help="metric trained against (default: %(default)s)",
    )
    parent_parser.add_argument(
        "-d",
        "--output_directory",
        type=str,
        default="./output/",
        help="path of output directory. Optional, required for output json file, results per image. Default will just print the output results.",
    )
    parent_parser.add_argument(
        "-o",
        "--output-file",
        type=str,
        default="",
        help="output json file name, (default: architecture-entropy_coder.json)",
    )
    parent_parser.add_argument(
        "--per-image",
        action="store_true",
        help="store results for each image of the dataset, separately",
    )
    parser = argparse.ArgumentParser(
        description="Evaluate a model on an image dataset.", add_help=True
    )
    subparsers = parser.add_subparsers(help="model source", dest="source")

    # Options for pretrained models
    pretrained_parser = subparsers.add_parser("pretrained", parents=[parent_parser])
    pretrained_parser.add_argument(
        "-q",
        "--quality",
        dest="qualities",
        type=str,
        default="1",
        help="Pretrained model qualities. (example: '1,2,3,4') (default: %(default)s)",
    )

    checkpoint_parser = subparsers.add_parser("checkpoint", parents=[parent_parser])
    checkpoint_parser.add_argument(
        "-p",
        "--path",
        dest="checkpoint_paths",
        type=str,
        nargs="*",
        required=True,
        help="checkpoint path",
    )
    checkpoint_parser.add_argument(
        "--no-update",
        action="store_true",
        help="Disable the default update of the model entropy parameters before eval",
    )
    return parser


def main(argv):
    parser = setup_args()
    args = parser.parse_args(argv)

    if args.origin_net == 2:
        if args.data == 0:
            print("using KITTI")
            stereo = 'KITTI_Stereo'
            test_dataset = PairKitti(path=args.dataset, set_type='test', stereo=stereo, Gauss=0, resize=[128,256])
            test_dataloader = DataLoader(
            test_dataset,
            batch_size=1,
            num_workers=4,
            shuffle=False,
            pin_memory=1,
            )
        elif args.data == 1:
            print("using cityscapes")
            test_dataset = PairCityscape(path=args.dataset, set_type="test", resize=[128,256])
            test_dataloader = DataLoader(
            test_dataset,
            batch_size=1,
            num_workers=4,
            shuffle=False,
            pin_memory=1,
            )
        elif args.data == 2:
            print("using LDMIC cityscapes")
            test_dataset = StereoImageDataset(ds_type='test', ds_name='cityscapes', root=args.dataset)
            test_dataloader = DataLoader(
            test_dataset,
            batch_size=1,
            num_workers=4,
            shuffle=False,
            pin_memory=1,
            )
        elif args.data == 3:
            print("using one LDMIC cityscapes")
            test_dataset = StereoImageDataset_one(ds_type='test', ds_name='cityscapes', root=args.dataset)
            test_dataloader = DataLoader(
            test_dataset,
            batch_size=1,
            num_workers=1,
            shuffle=False,
            pin_memory=1,
            )
        elif args.data == 4:
            print("using Nature picture")
            test_dataset = StereoImageDataset_one(ds_type='test', ds_name='nature', root=args.dataset)
            test_dataloader = DataLoader(
            test_dataset,
            batch_size=1,
            num_workers=1,
            shuffle=False,
            pin_memory=1,
            )
        elif args.data == 5:
            print("using kodak24 dataset")
            test_dataset = Kodak24(root=args.dataset)
            test_dataloader = DataLoader(
            test_dataset,
            batch_size=1,
            num_workers=0,
            shuffle=False,
            pin_memory=1,
            )
        elif args.data == 6:
            print("using KITTI General dataset")
            test_dataset = PairKitti(path=args.dataset, set_type='test', stereo=None, Gauss=0, resize=[128,256])
            test_dataloader = DataLoader(
            test_dataset,
            batch_size=1,
            num_workers=4,
            shuffle=False,
            pin_memory=1,
            )
        elif args.data == 7:
            print("using shift KITTI Stereo dataset")
            stereo = 'KITTI_Stereo'
            test_dataset = PairKitti_shift(path=args.dataset, set_type='test', stereo=stereo, Gauss=0, resize=[128,256], shift=args.shift)
            test_dataloader = DataLoader(
            test_dataset,
            batch_size=1,
            num_workers=4,
            shuffle=False,
            pin_memory=1,
            )
        elif args.data == 8:
            print("using shift KITTI Stereo noise dataset")
            stereo = 'KITTI_Stereo'
            test_dataset = PairKitti_noise(path=args.dataset, set_type='test', stereo=stereo, Gauss=0, resize=[128,256], shift=args.shift)
            test_dataloader = DataLoader(
            test_dataset,
            batch_size=1,
            num_workers=4,
            shuffle=False,
            pin_memory=1,
            )
    if args.source not in ["checkpoint", "pretrained"]:
        print("Error: missing 'checkpoint' or 'pretrained' source.", file=sys.stderr)
        parser.print_help()
        raise SystemExit(1)
    

    model_name = 'Final_structure'


    description = (
        "entropy-estimation" if args.entropy_estimation else args.entropy_coder
    )
    if args.origin_net != 2:
        filepaths = collect_images(args.dataset)
        if len(filepaths) == 0:
            print("Error: no images found in directory.", file=sys.stderr)
            raise SystemExit(1)


    compressai.set_entropy_coder(args.entropy_coder)

    # create output directory
    if args.output_directory:
        Path(args.output_directory).mkdir(parents=True, exist_ok=True)

    if args.source == "pretrained":
        args.qualities = [int(q) for q in args.qualities.split(",") if q]
        runs = sorted(args.qualities)
        opts = (args.architecture, args.metric)
        load_func = load_pretrained
        log_fmt = "\rEvaluating {0} | {run:d}"
    else:
        runs = args.checkpoint_paths
        opts = (args.origin_net,args.architecture, args.no_update)
        load_func = load_checkpoint
        log_fmt = "\rEvaluating {run:s}"

    results = defaultdict(list)
    for run in runs:
        if args.verbose:
            sys.stderr.write(log_fmt.format(*opts, run=run))
            sys.stderr.flush()
        model = load_func(*opts, run)
        if args.source == "pretrained":
            trained_net = f"{args.architecture}-{args.metric}-{run}-{description}"
        else:
            cpt_name = Path(run).name[: -len(".tar.pth")]  # removesuffix() python3.9
            trained_net = f"{cpt_name}-{description}"
        print(f"Using trained model {trained_net}", file=sys.stderr)
        if args.cuda and torch.cuda.is_available():
            model = model.to("cuda")
        args_dict = vars(args)
        if args.origin_net == 2:
            metrics = eval_model(
                model,
                args.output_directory,
                args.dataset,
                trained_net=trained_net,
                description=description,
                dataloader=test_dataloader,
                **args_dict,
            )
            for k, v in metrics.items():
                results[k].append(v)
        else:
            metrics = eval_model(
                model,
                args.output_directory,
                args.dataset,
                filepaths=filepaths,
                trained_net=trained_net,
                description=description,
                **args_dict,
            )
            for k, v in metrics.items():
                results[k].append(v)


    if args.verbose:
        sys.stderr.write("\n")
        sys.stderr.flush()

    description = (
        "entropy estimation" if args.entropy_estimation else args.entropy_coder
    )
    output = {
        "name": f"{args.checkpoint_paths[0]}",
        "description": f"Inference ({description})",
        "results": results,
    }
    args.output_file = args.checkpoint_paths[0].split('/')[-1] + "_" + description + ("shift_"+ str(args.shift) if args.data==7 else "") + ".json"
    print(args.output_file)
    if args.output_directory:
        output_file = (
            args.output_file
            if args.output_file
            else f"{args.architecture}-{description}"
        )

        with (Path(f"{args.output_directory}/{output_file}").with_suffix(".json")).open(
            "wb"
        ) as f:
            f.write(json.dumps(output, indent=2).encode())

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
