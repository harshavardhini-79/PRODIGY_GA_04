import torch
from torch.utils.data import DataLoader
from dataset import FacadesDataset
from models import Generator, Discriminator
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision.utils import save_image
import os
os.makedirs("results", exist_ok=True)
# Load dataset
dataset = FacadesDataset("dataset")
loader = DataLoader(dataset, batch_size=1, shuffle=True)

# Models
G = Generator()
D = Discriminator()

# Loss
criterion = nn.BCELoss()
L1 = nn.L1Loss()

# Optimizers
opt_G = optim.Adam(G.parameters(), lr=0.0002)
opt_D = optim.Adam(D.parameters(), lr=0.0002)

# Training loop
for epoch in range(5):
    for i, (x, y) in enumerate(loader):

        # Generate fake image
        fake = G(x)
        fake = F.interpolate(fake, size=(256, 256))

        # Train Discriminator
        D_real = D(x, y)
        D_fake = D(x, fake.detach())

        loss_D = criterion(D_real, torch.ones_like(D_real)) + \
                 criterion(D_fake, torch.zeros_like(D_fake))

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # Train Generator
        D_fake = D(x, fake)

        loss_G = criterion(D_fake, torch.ones_like(D_fake)) + \
                 100 * L1(fake, y)

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        print(f"Epoch {epoch} Batch {i} Loss D: {loss_D.item()} Loss G: {loss_G.item()}")
save_image(x, f"results/input_{epoch}_{i}.png")
save_image(fake, f"results/generated_{epoch}_{i}.png")
save_image(y, f"results/real_{epoch}_{i}.png")