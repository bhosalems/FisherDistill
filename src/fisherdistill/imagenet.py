"""One-step class-conditional ImageNet 64x64 generators (EDM teacher) refined with FisherDistill."""
import os

import torch

from .edm_networks import EDMPrecond

HF_REPO = "mbhosale/FisherDistill"

# name -> (weights file in HF_REPO, sigma at which the one-step generator is queried, run the UNet in fp16)
MODELS = {
    "dmd2": ("imagenet64/fisherdistill_dmd2_imagenet64.safetensors", 80.0, False),  # FisherDistill on DMD, FID 1.40
    "sid": ("imagenet64/fisherdistill_sid_imagenet64.safetensors", 2.5, True),      # FisherDistill on SiD, FID 1.34
}

# ADM ("DhariwalUNet") configuration of the EDM ImageNet-64 teacher, shared by both generators.
ADM_CONFIG = dict(
    img_resolution=64, img_channels=3, label_dim=1000, sigma_min=0, sigma_max=float("inf"), sigma_data=0.5,
    model_type="DhariwalUNet", augment_dim=0, model_channels=192, channel_mult=[1, 2, 3, 4], channel_mult_emb=4,
    num_blocks=3, attn_resolutions=[32, 16, 8], dropout=0.0, label_dropout=0,
)


def _resolve(weights):
    if os.path.isfile(weights):
        return weights
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_REPO, weights)


def load_generator(name="sid", weights=None, device="cuda"):
    """Build the generator and load its weights (local file, or downloaded from the Hugging Face Hub)."""
    from safetensors.torch import load_file
    file, sigma, fp16 = MODELS[name]
    net = EDMPrecond(use_fp16=fp16 and torch.device(device).type == "cuda", **ADM_CONFIG)
    net.load_state_dict(load_file(_resolve(weights or file)), strict=True)
    net.init_sigma = sigma
    return net.eval().requires_grad_(False).to(device)


@torch.no_grad()
def generate(net, class_labels, seeds):
    """One network evaluation per image. Returns uint8 images, shape [N, 64, 64, 3]."""
    device = next(net.parameters()).device
    z = torch.stack([torch.randn(3, 64, 64, generator=torch.Generator().manual_seed(int(s))) for s in seeds]).to(device)
    c = torch.nn.functional.one_hot(torch.as_tensor(class_labels, device=device), 1000).float()
    sigma = torch.full((len(seeds),), net.init_sigma, device=device)
    x = net(z * net.init_sigma, sigma, c)
    return (x * 127.5 + 128).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
