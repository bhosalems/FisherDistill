"""Generate class-conditional ImageNet 64x64 samples with a one-step FisherDistill generator.

    python src/generate_imagenet.py --model sid --classes 1,207,980 --seeds 0-3 --outdir samples/imagenet
"""
import argparse
import os

from PIL import Image

from fisherdistill.imagenet import MODELS, generate, load_generator


def parse_range(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(MODELS), default="sid", help="sid: FisherDistill on SiD; dmd2: on DMD")
    ap.add_argument("--weights", default=None, help="local .safetensors file (default: download from the Hub repo mbhosale/FisherDistill)")
    ap.add_argument("--classes", default="0-7", help="ImageNet class indices, e.g. 1,207,980 or 0-15")
    ap.add_argument("--seeds", default="0", help="one image per (class, seed), e.g. 0-3")
    ap.add_argument("--outdir", default="samples/imagenet")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    net = load_generator(args.model, args.weights, args.device)
    jobs = [(c, s) for c in parse_range(args.classes) for s in parse_range(args.seeds)]
    os.makedirs(args.outdir, exist_ok=True)
    for i in range(0, len(jobs), args.batch):
        cls, seeds = zip(*jobs[i:i + args.batch])
        for c, s, img in zip(cls, seeds, generate(net, cls, seeds)):
            Image.fromarray(img).save(os.path.join(args.outdir, f"{args.model}_class{c:04d}_seed{s}.png"))
    print(f"wrote {len(jobs)} images to {args.outdir}")


if __name__ == "__main__":
    main()
