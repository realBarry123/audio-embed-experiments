import torch
from einops import rearrange
zs = torch.load("experiments/looped_vae/results/zs_600.pt")
drifts = torch.load("experiments/looped_vae/results/drifts_600.pt")
print(zs.shape)
zs = rearrange(zs, "t f c -> t (f c)")
print(zs.shape)

import matplotlib.pyplot as plt
from audembed.data import plot_latent, pca_reduce
reduced = pca_reduce(zs, pcs=3)
print(reduced.shape)
plot_latent(reduced)