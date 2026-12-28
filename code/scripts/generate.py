"""Pictures made by one diffusion model with seven settings (Section 7.3, Appendix B.10).      python scripts/generate.py   -> $IMAGES/generated.npy, .json

DiT-XL/2, 256 x 256 (facebook/DiT-XL-2-256, or a local copy in $DIT), deterministic sampler, classes drawn at random."""

import json
import os
import sys

import numpy as np
import torch
from diffusers import AutoencoderKL, Transformer2DModel

SETTINGS = [(10, 1.5), (50, 1.0), (50, 1.5), (50, 4.0), (10, 1.0), (25, 4.0), (5, 1.5)]  # (steps, guidance)
N, BATCH, device = 400, 10, torch.device("cuda")
source, folder = os.environ.get("DIT", "facebook/DiT-XL-2-256"), os.environ.get("IMAGES", "images")
net = Transformer2DModel.from_pretrained(source, subfolder="transformer", torch_dtype=torch.float16).to(device).eval()
vae = AutoencoderKL.from_pretrained(source, subfolder="vae").to(device).eval()
share = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000, device=device, dtype=torch.float64), 0).float()


@torch.no_grad()
def make(steps, guidance):
    draw, out = torch.Generator(device).manual_seed(7), []
    times = torch.linspace(999, 0, steps, device=device).round().long()
    for _ in range(0, N, BATCH):
        y = torch.randint(0, 1000, (BATCH,), device=device, generator=draw)
        x = torch.randn(BATCH, 4, 32, 32, device=device, generator=draw)
        for i, t in enumerate(times):
            both = guidance != 1
            z = torch.cat([x, x]) if both else x
            e = net(z.half(), timestep=t.expand(len(z)), class_labels=torch.cat([y, torch.full_like(y, 1000)]) if both else y).sample[:, :4].float()
            if both:  # as in the code of DiT: three of the four channels
                e, free = e[:BATCH].clone(), e[BATCH:]
                e[:, :3] = free[:, :3] + guidance * (e[:, :3] - free[:, :3])
            q, r = share[t], share[times[i + 1]] if i + 1 < steps else torch.ones((), device=device)
            x = r.sqrt() * (x - (1 - q).sqrt() * e) / q.sqrt() + (1 - r).sqrt() * e
        p = vae.decode(x / 0.18215).sample.clamp(-1, 1)
        out.append(((p + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


pictures = [make(*s) for s in SETTINGS]
np.save(f"{folder}/generated.npy", np.concatenate(pictures))
json.dump([[f"{s} steps, guidance {g}", N] for s, g in SETTINGS], open(f"{folder}/generated.json", "w"))
print("saved", len(pictures), "sets", file=sys.stderr)
