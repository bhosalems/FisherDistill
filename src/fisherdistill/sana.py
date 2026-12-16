"""One-step SANA 0.6B text-to-image generator (SiD-DiT) refined with FisherDistill."""
import torch

HF_REPO = "mbhosale/FisherDistill"
SUBFOLDER = "sana-0.6b"
BASE = "Efficient-Large-Model/Sana_600M_512px_diffusers"  # text encoder, tokenizer and VAE

# Prompt-enhancement instruction used for text encoding during SiD-DiT training and evaluation.
# It differs from the diffusers SanaPipeline default, so it must be passed explicitly.
COMPLEX_HUMAN_INSTRUCTION = [
    "Given a user prompt, generate an 'Enhanced prompt' that provides detailed visual descriptions suitable for image generation. Evaluate the level of detail in the user prompt:",
    "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, and spatial relationships to create vivid and concrete scenes.",
    "- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.",
    "Here are examples of how to transform or refine prompts:",
    "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.",
    "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a double-decker bus passing by towering glass skyscrapers.",
    "Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:",
    "User Prompt: ",
]


def load_pipeline(transformer=HF_REPO, base=BASE, device="cuda", subfolder=SUBFOLDER):
    """SanaPipeline (text encoder + VAE from the base model) with the FisherDistill one-step transformer.
    `transformer` is a Hub repo or local folder; the weights live in its `subfolder` (None for a flat folder)."""
    from diffusers import SanaPipeline, SanaTransformer2DModel
    dit = SanaTransformer2DModel.from_pretrained(transformer, subfolder=subfolder, torch_dtype=torch.float32)
    pipe = SanaPipeline.from_pretrained(base, transformer=dit, torch_dtype=torch.float32)
    pipe.text_encoder.to(torch.bfloat16)  # Gemma in bf16, transformer and VAE in fp32, as in the paper's evaluation
    return pipe.to(device)


@torch.no_grad()
def generate(pipe, prompts, seeds=None, resolution=512, latents=None):
    """One transformer evaluation per image, no classifier-free guidance. Returns uint8 images [N, H, W, 3].
    Noise comes from one CPU generator per seed, or pass `latents` of shape [N, 32, resolution/32, resolution/32]."""
    device = pipe.transformer.device
    h = resolution // 32
    if latents is not None:
        z = latents.to(device=device, dtype=torch.float32)
    else:
        z = torch.cat([torch.randn(1, 32, h, h, generator=torch.Generator().manual_seed(int(s))) for s in seeds]).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        emb, mask, _, _ = pipe.encode_prompt(list(prompts), do_classifier_free_guidance=False,
                                             complex_human_instruction=COMPLEX_HUMAN_INSTRUCTION, device=device)
        t = torch.ones(z.shape[0], device=device)  # one step from pure noise: t = 1
        v = pipe.transformer(hidden_states=z, encoder_hidden_states=emb, encoder_attention_mask=mask,
                             timestep=1000.0 * t, return_dict=False)[0]
        x0 = z - v  # rectified flow: x_t = (1 - t) x0 + t noise, v = noise - x0
        img = pipe.vae.decode(x0 / pipe.vae.config.scaling_factor, return_dict=False)[0]
    return (img.float() * 127.5 + 128).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
