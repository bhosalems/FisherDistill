# FisherDistill: Diffusion Distribution Distillation via Closed-Form Fisher Critics

[**Mahesh Bhosale**](https://bhosalems.github.io/)<sup>1</sup>, [**Yuanhao Zhai**](https://www.yhzhai.com/)<sup>2</sup>, [**Siwei Lyu**](https://cse.buffalo.edu/~siweilyu/)<sup>1</sup>, [**Junsong Yuan**](https://cse.buffalo.edu/~jsyuan/)<sup>1</sup>, [**David Doermann**](https://cse.buffalo.edu/~doermann/)<sup>1</sup>, [**Defang Chen**](https://defangchen.github.io/)<sup>3†</sup>

<sup>1</sup>University at Buffalo, SUNY &nbsp;·&nbsp; <sup>2</sup>Meta &nbsp;·&nbsp; <sup>3</sup>University of California, Berkeley

<sub>†Corresponding author.</sub>

[**Project page**](https://bhosalems.github.io/FisherDistill/) &nbsp;·&nbsp; [**arXiv**](https://arxiv.org/abs/2611.07604)

![1024×1024 samples from 2-step FisherDistill on SD3-Medium](docs/static/img/teaser_sd3.jpg)
<sub>1024×1024 samples from our 2-step FisherDistill built on 1.x-Distill Stage-I and distilled from SD3-Medium.</sub>

## Abstract

Recent advances in diffusion distillation have enabled high-quality image generation in only one or a few network function evaluations (NFEs). Despite their efficiency, aggressively distilled generators often retain a residual distribution gap from their multi-step teachers, motivating recent methods to introduce adversarial refinement with a learned discriminator. In this work, we ask whether such refinement necessarily requires a learned adversarial discriminator. We introduce FisherDistill, a simple alternative based on Fisher linear discriminant analysis. Using intermediate representations from the frozen teacher, we estimate the first- and second-order statistics of real and generated samples and derive a closed-form Fisher direction that maximally separates their feature distributions relative to within-class variation. This direction provides a lightweight refinement signal that complements the original distillation objective without requiring an additional adversarial discriminator or its optimization loop. Across multiple distillation frameworks, our approach consistently improves generation quality over their respective distilled baselines and substantially closes the gap to adversarially refined counterparts.

## Method

![FisherDistill overview](docs/static/img/overview.png)

FisherDistill augments an existing distillation framework without modifying its base objective. For each selected layer ℓ of the frozen teacher, features of real and generated images are taken at a fixed noise level t<sub>F</sub>. Real statistics are precomputed once; generated statistics are tracked online with an EMA. The closed-form Fisher direction

u\*<sub>ℓ</sub> = [ ½(Σ<sup>r</sup><sub>ℓ</sub> + Σ<sup>g</sup><sub>ℓ</sub>) + λ<sub>ℓ</sub>I ]<sup>−1</sup> (μ<sup>r</sup><sub>ℓ</sub> − μ<sup>g</sup><sub>ℓ</sub>)

defines a signed margin r<sub>ℓ</sub>(f) and a closed-form critic D<sup>F</sup><sub>ℓ</sub>(f) = σ(r<sub>ℓ</sub>(f)). The generator is trained with the non-saturating loss −log D<sup>F</sup><sub>ℓ</sub> averaged over the selected layers, added to the base distillation loss. Gradients flow through the frozen teacher into the generator only. There is no learned discriminator and no adversarial min-max loop. The critic is one step lagged, so it never scores the features it was estimated from.

## Results

### Class-conditional ImageNet 64×64 (EDM teacher, NFE = 1)

| Method | FID ↓ | Prec. ↑ | Rec. ↑ |
|---|---:|---:|---:|
| DMD | 2.64 | 0.76 | 0.59 |
| DMD2† (GAN) | 1.42 | 0.74 | 0.60 |
| SwD-MMD† (on DMD) | 1.44 | 0.73 | 0.61 |
| FD-loss† (on DMD) | 2.28 | 0.77 | 0.58 |
| RealUID† (on DMD) | 3.07 | 0.74 | 0.58 |
| **FisherDistill (on DMD)** | **1.40** | 0.74 | 0.62 |
| SiD (α = 1.2) | 1.54 | 0.74 | 0.63 |
| SiD²A† (GAN, α = 1.0) | 1.31 | 0.74 | 0.62 |
| SwD-MMD† (on SiD) | 1.55 | 0.76 | 0.61 |
| FD-loss† (on SiD) | 1.43 | 0.76 | 0.60 |
| RealUID† (on SiD) | 1.45 | 0.74 | 0.62 |
| **FisherDistill (on SiD)** | **1.34** | 0.76 | 0.63 |

### Text-to-image, zero-shot COCO-2014

| Teacher · framework | Method | NFE | FID ↓ | CLIP ↑ | GenEval ↑ | HPSv2 ↑ | PickScore ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| SD v1.5 · DMD2 | DMD2† (GAN) | 1 | 8.58 | 0.300 | 0.343 | 0.256 | 20.00 |
| | SwD-MMD† | 1 | 9.68 | 0.303 | 0.344 | 0.256 | 20.04 |
| | FD-loss† | 1 | 8.75 | 0.302 | 0.340 | 0.255 | 20.01 |
| | RealUID† | 1 | 9.37 | 0.303 | 0.352 | 0.256 | 20.06 |
| | **FisherDistill** | 1 | **8.46** | 0.304 | 0.348 | 0.257 | 20.07 |
| SD3-Medium · 1.x-Distill | Stage II† (GAN) | 2 | 30.20 | 0.330 | 0.655 | 0.288 | 22.59 |
| | RealUID† | 2 | 34.03 | 0.326 | 0.641 | 0.279 | 21.99 |
| | **FisherDistill** | 2 | **29.54** | 0.330 | 0.682 | 0.294 | 22.37 |
| SANA 0.6B · SiD-DiT | SiD²A-DiT† (GAN) | 1 | 34.13 | 0.298 | 0.486 | 0.244 | 21.00 |
| | RealUID† | 1 | 31.87 | 0.320 | 0.590 | 0.274 | 21.46 |
| | **FisherDistill** | 1 | **25.24** | 0.326 | 0.597 | 0.286 | 21.80 |
| SANA 1.6B · SiD-DiT | SiD²A-DiT† (GAN) | 1 | 28.58 | 0.323 | 0.615 | 0.289 | 21.81 |
| | RealUID† | 1 | 34.28 | 0.322 | 0.578 | 0.279 | 21.60 |
| | **FisherDistill** | 1 | **26.73** | 0.326 | 0.603 | 0.289 | 21.73 |

† Reproduced with the official code under a matched training budget. Each group is evaluated with its base framework's protocol; compare within a group only. Full tables (including teachers, Aesthetic and ImageReward scores) are in the paper and on the [project page](https://bhosalems.github.io/FisherDistill/).

- The one-step FisherDistill SANA models match or surpass their 20-step teachers in FID (25.24 vs. 26.38 at 0.6B; 26.73 vs. 26.83 at 1.6B).
- FisherDistill reaches its reported checkpoint with fewer refinement samples and fewer GPU-hours than the matched GAN arm in all six settings, e.g. **2.7× fewer GPU-hours** (63.7 vs. 173.3) and **2.0× fewer samples** (6.24M vs. 12.64M) on DMD2 ImageNet-64, and **2.6× fewer GPU-hours** (40.6 vs. 106.0) on SD3-Medium.

## Checkpoints and inference

We release one-step FisherDistill generators in one Hugging Face repository, [🤗 mbhosale/FisherDistill](https://huggingface.co/mbhosale/FisherDistill), with inference code in [`src/`](src/). The training code is not part of this release.

| Model | Setting | NFE | FID | Weights |
|---|---|---:|---:|---|
| FisherDistill on SiD | ImageNet 64×64, class-conditional (EDM teacher) | 1 | 1.34 | [`imagenet64/fisherdistill_sid_imagenet64.safetensors`](https://huggingface.co/mbhosale/FisherDistill/blob/main/imagenet64/fisherdistill_sid_imagenet64.safetensors) |
| FisherDistill on DMD | ImageNet 64×64, class-conditional (EDM teacher) | 1 | 1.40 | [`imagenet64/fisherdistill_dmd2_imagenet64.safetensors`](https://huggingface.co/mbhosale/FisherDistill/blob/main/imagenet64/fisherdistill_dmd2_imagenet64.safetensors) |
| FisherDistill on SiD-DiT | Text-to-image 512×512, SANA 0.6B teacher | 1 | 25.24 | [`sana-0.6b/`](https://huggingface.co/mbhosale/FisherDistill/tree/main/sana-0.6b) |

```bash
pip install -r src/requirements.txt
cd src

# ImageNet 64x64: one image per (class, seed)
python generate_imagenet.py --model sid --classes 1,207,980 --seeds 0-3 --outdir ../samples/imagenet

# SANA 0.6B text-to-image, one step, no CFG (text encoder and VAE come from Efficient-Large-Model/Sana_600M_512px_diffusers)
python generate_sana.py --prompt "a red fox in the snow at golden hour, detailed fur" --seeds 0-3 --outdir ../samples/sana
```

Weights are downloaded from the Hugging Face Hub on first use. Pass `--weights` (ImageNet, a local `.safetensors` file) or `--transformer` (SANA, a local copy of the repository) to skip the download. FIDs are from the paper's tables. Re-evaluating the released files with the paper's protocol gives FID 1.37 (SiD, mean of 3 trials), 1.42 (DMD) and 25.21 (SANA 0.6B, CLIP 0.326), within evaluation noise of the reported values.

**Licences.** The ImageNet generators are derived from the EDM ImageNet-64 teacher and use NVIDIA's EDM network code (`src/fisherdistill/edm_networks.py`), both under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The SANA generator is derived from SANA 0.6B and SiD-DiT and follows the [NVIDIA SANA licence](https://huggingface.co/Efficient-Large-Model/Sana_600M_512px_diffusers) (Gemma terms apply to the text encoder). All released weights are for non-commercial research use.

## Citation

```bibtex
@article{bhosale2026fisherdistill,
  title   = {FisherDistill: Diffusion Distribution Distillation via Closed-Form Fisher Critics},
  author  = {Bhosale, Mahesh and Zhai, Yuanhao and Lyu, Siwei and Yuan, Junsong and Doermann, David and Chen, Defang},
  journal = {arXiv preprint arXiv:2611.07604},
  year    = {2026}
}
```
