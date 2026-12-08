# Conv VAE for 14x28 tile windows.
#
# The encoder goes from 8x14x28 to 32x14x28, then 64x7x14, then 128x4x7, and then to mu and logvar.
# The decoder goes from z to 64x7x14, then 32x14x28, then 8x14x28 logits.
# The decoder only upsamples once, from 7x14 to 14x28, so it is not a mirror of the
# encoder. That avoids going from 4x7 to 7x14, which does not double cleanly.

import torch
import torch.nn as nn
from tiles import NUM_CLASSES

LATENT_DIM = 32


class VAE(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(num_classes, 32, 3, stride=1, padding=1),  # 14x28
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),           # 7x14
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),          # 4x7
            nn.ReLU(),
            nn.Flatten(),
        )
        enc_out = 128 * 4 * 7
        self.fc_mu = nn.Linear(enc_out, latent_dim)
        self.fc_logvar = nn.Linear(enc_out, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, 64 * 7 * 14)
        self.decoder = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),                      # 7x14
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),   # 14x28
            nn.ReLU(),
            nn.Conv2d(32, num_classes, 3, padding=1),             # logits for each tile
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        # z is mu plus sigma times eps, so gradients flow through mu and logvar
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z):
        h = self.fc_dec(z).view(-1, 64, 7, 14)
        return self.decoder(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z)
        return logits, mu, logvar, z
