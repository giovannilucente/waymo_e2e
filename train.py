import os
from pathlib import Path
import torch
import json
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.transforms import Compose, ToTensor, Normalize, ColorJitter, RandomApply, RandomRotation, RandomAffine, Lambda, Resize
from dataset import DatasetE2E
from tqdm import tqdm
from models.CVAE import CVAE
from loss_functions import *
from torchvision.transforms.functional import pad

def get_beta(epoch, max_epochs, start=0.0, end=1.0, midpoint=100, slope=10):
    x = (epoch - midpoint) / slope
    beta = start + (end - start) / (1 + np.exp(-x))
    return float(beta)


# -------- Train/Validation Function -------- #
def run_epoch(model, dataloader, criterion, optimizer=None, beta=0.1, scale=10):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_recon_loss = 0.0
    total_kl_loss = 0.0
    total_gen_loss = 0.0
    total_ade = 0.0
    loop = tqdm(dataloader, desc="Training" if is_train else "Validating")

    with torch.set_grad_enabled(is_train):
        for batch_idx, batch in enumerate(loop):
            cameras = batch["images"].to(device)         # (B, num_cameras, CHANNELS, W, H)
            target = batch["future_trajectory"].to(device)
            intent = batch["intent"]
            
            recon, kl_values = model(target, cameras, intent)
            loss, recon_loss, kl_loss = criterion(recon, target, kl_values, beta=beta)

            gen = model.generate(cameras, intent, batch=cameras.shape[0], device=device)
            gen_loss = F.mse_loss(target, gen)
            ade = compute_ADE(gen, target, scale)

            loss +=gen_loss

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_kl_loss += kl_loss.item()
            total_gen_loss +=gen_loss.item()
            total_ade += ade.item()

            avg_loss_so_far = total_loss / (batch_idx + 1)
            avg_recon_loss = total_recon_loss / (batch_idx + 1)
            avg_kl_loss = total_kl_loss / (batch_idx + 1)
            avg_gen_loss = total_gen_loss / (batch_idx + 1)
            avg_ade = total_ade / (batch_idx + 1)

            loop.set_postfix({'rec': avg_recon_loss, 'kl': avg_kl_loss, 'gen': avg_gen_loss, 'ade': avg_ade})

    return total_loss / len(dataloader), avg_ade


# -------- Save Function -------- #
def save_validation_predictions(model, dataloader, device, output_dir, num_examples=50, scale=10):
    model.eval()
    os.makedirs(output_dir, exist_ok=True)
    saved = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"[SAVE]")):
            if batch_idx % 100 != 0:
                continue

            cameras = batch["images"].to(device)        # (B, T, CAMERAS, CHANNELS, H, W)
            target = batch["future_trajectory"].to(device)
            intent = batch["intent"]

            pred = model.generate(cameras, intent, batch=cameras.shape[0], device=device)

            cameras = cameras.cpu()
            target = target.cpu()
            pred = pred.cpu()

            pred = pred
            target = target

            pred = torch.cumsum(pred, dim=1) * scale
            target = torch.cumsum(target, dim=1) * scale

            fig, ax = plt.subplots(1, 2, figsize=(12, 6))
            img = cameras[0, 0]

            ax[0].imshow(img.permute(1, 2, 0))
            ax[0].set_title("Input image")
            ax[0].axis("off")

            gt = target[0].numpy()
            pr = pred[0].numpy()

            ax[1].plot(gt[:, 0], gt[:, 1], "-o", markersize=3, label="Ground truth")
            ax[1].plot(pr[:, 0], pr[:, 1], "-o", markersize=3, label="Generated")
            ax[1].scatter(0, 0, c="red", marker="*", s=120, label="Vehicle")

            ax[1].set_xlabel("Forward [m]")
            ax[1].set_ylabel("Left [m]")
            ax[1].axis("equal")
            ax[1].grid(True)
            ax[1].legend()
            ax[1].set_title("Trajectory")

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f"sample_{saved:03d}.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)

            saved += 1

            if saved >= num_examples:
                return


if __name__ == "__main__":
    # --- Settings ---
    epochs = 10
    batch_size = 4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device: ", device)

    img_size = 256
    traj_len = 20
    past_traj_len = 20
    num_cameras = 8
    scale = 1.0
    max_samples = None
    hidden_dim = 128
    latent_dim = 64

    root_dir = "dataset_root"

    # --- Datasets ---
    train_set = DatasetE2E(root_dir=root_dir, split="training", future_traj_points=traj_len, past_traj_points=past_traj_len, img_size=img_size, scale=scale, max_samples=max_samples)
    val_set = DatasetE2E(root_dir=root_dir, split="val", future_traj_points=traj_len, past_traj_points=past_traj_len, img_size=img_size, scale=scale, max_samples=max_samples)

    train_loader = DataLoader(train_set, batch_size=batch_size, num_workers=4, pin_memory=True, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,  num_workers=4, pin_memory=True)

    # --- Model, Loss, Optimizer ---
    model = CVAE(hidden_dim=hidden_dim, input_dim=2, input_len=traj_len, img_size=img_size, latent_dim=latent_dim, num_cameras=num_cameras)
    model = model.to(device)
    model_name = "simpleCVAE"
    
    criterion = reconstruction_kld
    loss_name = "reconstruction_kld"

    beta_start = 0.0
    beta_end = 1.0

    beta_annealer = BetaAnnealer(
        beta_start=beta_start,
        beta_end=beta_end,
        n_steps=epochs,
        schedule='sigmoid'
    )

    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    best_val_loss = float('inf')
    results_dir = Path("results") / f"{model_name}_{loss_name}"
    model_path = results_dir / "best_model.pt"
    results_dir.mkdir(parents=True, exist_ok=True)

    # --- Training Loop ---
    for epoch in range(1, epochs + 1):
        beta = beta_annealer.step()
        print(f"\nEpoch {epoch}/{epochs} | Beta: {beta:.4f}")
        train_loss, train_ade = run_epoch(model, train_loader, criterion, optimizer, beta=beta, scale=scale)
        val_loss, val_ade = run_epoch(model, val_loader, criterion, scale=scale)
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_validation_predictions(model, val_loader, device, results_dir / f"predictions", num_examples=50, scale=scale)
            torch.save(model.state_dict(), model_path)
            metrics = {
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "train_ade": float(train_ade),
                "val_ade": float(val_ade),
            }
            with open(results_dir / "metrics.json", "w") as f:
                json.dump(metrics, f, indent=4)
            print(f"Saved new best model at epoch {epoch}")

    
