import os
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from tqdm import tqdm

import soundfile as sf

from audembed.audio_datasets import AudioSetDataset
from audembed.models import VAEWrapper
from audembed.data import plot_latent

if not load_dotenv():
    raise SystemExit("No .env file found, please make one in the root directory")

CACHE_PATH = os.getenv("CACHE_PATH")
DEVICE = os.getenv("DEVICE")

if not CACHE_PATH or not DEVICE:
    raise ValueError("Missing required environment variables: CACHE_PATH, DEVICE")

model = VAEWrapper(cache_path=CACHE_PATH, device=DEVICE)
dataset = AudioSetDataset(cache_path="datasets", device=DEVICE) # hard drive is slow, use local disk
loader = dataset.get_minimal_loader()

LOOPS = 600

def normalize(x):
    """
    mean = x.mean().item()
    std = x.std().item()
    return (x - mean) / (std + 1e-6)
    """
    # x = x * (ref_rms / (x.pow(2).mean().sqrt() + 1e-8))
    return x.clamp(-1, 1)

drifts = []
zs = []

for x in loader:
    with torch.no_grad():
        x = normalize(x)
        for i in tqdm(range(LOOPS)):
            if i % 32 == 0:
                sf.write(f"experiments/looped_vae/results/loopy_{i}.wav", x[0].T.detach().cpu(), 44100)
            x_prev = x.clone()
            z = model.encode(x)
            zs.append(z)
            x = model.decode(z)
            clip_frac = (x.abs() > 1).float().mean().item()
            print(clip_frac)
            x = normalize(x)
            padding = (x_prev.shape[-1] - x.shape[-1]) //2
            x = F.pad(x, (padding, padding)) # pad last dimension (time)
            drift = F.mse_loss(x, x_prev).item()
            drifts.append(drift)
            print(drift)
            print(x.min().item(), x.max().item())
    break

sf.write(f"experiments/looped_vae/results/loopy_{LOOPS}.wav", x[0].T.detach().cpu(), 44100)
zs = torch.cat(zs, dim=0) # (t, frames, channels)
print(zs.shape)
torch.save(zs, f"experiments/looped_vae/results/zs_{LOOPS}.pt")
torch.save(torch.Tensor(drifts), f"experiments/looped_vae/results/drifts_{LOOPS}.pt")

import matplotlib.pyplot as plt

plt.plot(drifts)
plt.show()