"""Generate 512x512 images from text with the one-step FisherDistill SANA 0.6B generator.

    python src/generate_sana.py --prompt "a red fox in the snow, golden hour" --seeds 0-3
    python src/generate_sana.py --prompt_file prompts.txt --outdir samples/sana
"""
import argparse
import os

from PIL import Image

from fisherdistill.sana import BASE, HF_REPO, generate, load_pipeline


def parse_range(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", action="append", default=[], help="may be given several times")
    ap.add_argument("--prompt_file", default=None, help="one prompt per line")
    ap.add_argument("--seeds", default="0", help="one image per (prompt, seed), e.g. 0-3")
    ap.add_argument("--transformer", default=HF_REPO, help="Hub repo, or a local copy of it (weights in its sana-0.6b/ subfolder)")
    ap.add_argument("--base", default=BASE, help="SANA pipeline providing the text encoder and VAE")
    ap.add_argument("--outdir", default="samples/sana")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    prompts = list(args.prompt)
    if args.prompt_file:
        with open(args.prompt_file) as f:
            prompts += [line.strip() for line in f if line.strip()]
    if not prompts:
        ap.error("give --prompt or --prompt_file")

    pipe = load_pipeline(args.transformer, args.base, args.device)
    os.makedirs(args.outdir, exist_ok=True)
    for p_idx, prompt in enumerate(prompts):
        seeds = parse_range(args.seeds)
        for s, img in zip(seeds, generate(pipe, [prompt] * len(seeds), seeds)):
            Image.fromarray(img).save(os.path.join(args.outdir, f"p{p_idx:03d}_seed{s}.png"))
    print(f"wrote {len(prompts) * len(parse_range(args.seeds))} images to {args.outdir}")


if __name__ == "__main__":
    main()
