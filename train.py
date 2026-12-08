import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import DatasetE2E
from loss_functions import BetaAnnealer, compute_ADE, reconstruction_kld
from models.CVAE import CVAE
from models.TrajectoryRegressor import TrajectoryRegressor


class CVAETrainingAdapter:
    def __init__(self, model):
        self.model = model

    def training_step(self, images, intent, target, beta):
        reconstruction, kl_values = self.model(target, images, intent)
        loss, reconstruction_loss, kl_loss = reconstruction_kld(
            reconstruction, target, kl_values, beta=beta
        )
        prediction = self.predict(images, intent)
        generation_loss = F.mse_loss(prediction, target)
        return (
            loss + generation_loss,
            prediction,
            reconstruction_loss,
            kl_loss,
            generation_loss,
        )

    def predict(self, images, intent):
        return self.model.generate(
            images, intent, batch=images.shape[0], device=images.device
        )


class RegressionTrainingAdapter:
    def __init__(self, model):
        self.model = model

    def training_step(self, images, intent, target, beta):
        prediction = self.predict(images, intent)
        loss = F.mse_loss(prediction, target)
        no_kl_loss = loss.new_zeros(())
        no_generation_loss = loss.new_zeros(())
        return loss, prediction, loss, no_kl_loss, no_generation_loss

    def predict(self, images, intent):
        return self.model(images, intent)


def build_training_adapter(model_type, hidden_dim, latent_dim, img_size, traj_len, num_cameras):
    if model_type == "cvae":
        model = CVAE(
            hidden_dim=hidden_dim,
            input_dim=2,
            input_len=traj_len,
            img_size=img_size,
            latent_dim=latent_dim,
            num_cameras=num_cameras,
        )
        return CVAETrainingAdapter(model)
    if model_type == "regressor":
        model = TrajectoryRegressor(
            input_len=traj_len,
            num_cameras=num_cameras,
            hidden_dim=hidden_dim,
        )
        return RegressionTrainingAdapter(model)
    raise ValueError(f"Unknown model type: {model_type}")


def run_epoch(adapter, dataloader, device, optimizer=None, beta=0.0, scale=1.0):
    is_train = optimizer is not None
    adapter.model.train(is_train)

    total_loss = 0.0
    total_reconstruction_loss = 0.0
    total_kl_loss = 0.0
    total_generation_loss = 0.0
    total_ade = 0.0
    batch_count = 0
    loop = tqdm(dataloader, desc="Training" if is_train else "Validating")

    with torch.set_grad_enabled(is_train):
        for batch_idx, batch in enumerate(loop):
            batch_count = batch_idx + 1
            images = batch["images"].to(device)
            target = batch["future_trajectory"].to(device)
            intent = batch["intent"]

            loss, prediction, reconstruction_loss, kl_loss, generation_loss = (
                adapter.training_step(images, intent, target, beta)
            )

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            total_reconstruction_loss += reconstruction_loss.item()
            total_kl_loss += kl_loss.item()
            total_generation_loss += generation_loss.item()
            total_ade += compute_ADE(prediction, target, scale).item()

            batches = batch_idx + 1
            loop.set_postfix(
                {
                    "loss": total_loss / batches,
                    "rec": total_reconstruction_loss / batches,
                    "kl": total_kl_loss / batches,
                    "gen": total_generation_loss / batches,
                    "ade": total_ade / batches,
                }
            )

    if batch_count == 0:
        raise ValueError("Cannot run an epoch with an empty dataloader")

    return total_loss / batch_count, total_ade / batch_count


def save_validation_predictions(
    adapter, dataloader, device, output_dir, num_examples=50, scale=1.0
):
    adapter.model.eval()
    os.makedirs(output_dir, exist_ok=True)
    saved = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="[SAVE]")):
            if batch_idx % 100 != 0:
                continue

            images = batch["images"].to(device)
            target = batch["future_trajectory"].to(device)
            prediction = adapter.predict(images, batch["intent"])

            image = images[0, 0].cpu()
            target = torch.cumsum(target[0].cpu(), dim=0) * scale
            prediction = torch.cumsum(prediction[0].cpu(), dim=0) * scale

            fig, ax = plt.subplots(1, 2, figsize=(12, 6))
            ax[0].imshow(image.permute(1, 2, 0))
            ax[0].set_title("Input image")
            ax[0].axis("off")

            ax[1].plot(
                target[:, 0].numpy(),
                target[:, 1].numpy(),
                "-o",
                markersize=3,
                label="Ground truth",
            )
            ax[1].plot(
                prediction[:, 0].numpy(),
                prediction[:, 1].numpy(),
                "-o",
                markersize=3,
                label="Predicted",
            )
            ax[1].scatter(0, 0, c="red", marker="*", s=120, label="Vehicle")
            ax[1].set_xlabel("Forward [m]")
            ax[1].set_ylabel("Left [m]")
            ax[1].axis("equal")
            ax[1].grid(True)
            ax[1].legend()
            ax[1].set_title("Trajectory")

            plt.tight_layout()
            plt.savefig(
                os.path.join(output_dir, f"sample_{saved:03d}.png"),
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(fig)

            saved += 1
            if saved >= num_examples:
                return


if __name__ == "__main__":
    # Select "cvae" or "regressor"; the epoch loop uses the same adapter interface.
    model_type = "cvae"
    epochs = 10
    batch_size = 4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    img_size = 256
    traj_len = 20
    past_traj_len = 20
    num_cameras = 8
    scale = 1.0
    max_samples = None
    hidden_dim = 128
    latent_dim = 64
    root_dir = "dataset_root"

    print(f"Device: {device}")
    train_set = DatasetE2E(
        root_dir=root_dir,
        split="training",
        future_traj_points=traj_len,
        past_traj_points=past_traj_len,
        img_size=img_size,
        scale=scale,
        max_samples=max_samples,
    )
    val_set = DatasetE2E(
        root_dir=root_dir,
        split="val",
        future_traj_points=traj_len,
        past_traj_points=past_traj_len,
        img_size=img_size,
        scale=scale,
        max_samples=max_samples,
    )
    train_loader = DataLoader(
        train_set, batch_size=batch_size, num_workers=4, pin_memory=True, shuffle=True
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, num_workers=4, pin_memory=True, shuffle=False
    )

    adapter = build_training_adapter(
        model_type, hidden_dim, latent_dim, img_size, traj_len, num_cameras
    )
    adapter.model = adapter.model.to(device)
    optimizer = optim.Adam(adapter.model.parameters(), lr=1e-4)

    beta_annealer = (
        BetaAnnealer(
            beta_start=0.0,
            beta_end=1.0,
            n_steps=epochs,
            schedule="sigmoid",
        )
        if model_type == "cvae"
        else None
    )

    loss_name = "reconstruction_kld" if model_type == "cvae" else "mse"
    results_dir = Path("results") / f"{model_type}_{loss_name}"
    model_path = results_dir / "best_model.pt"
    results_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        beta = beta_annealer.step() if beta_annealer is not None else 0.0
        print(f"\nEpoch {epoch}/{epochs} | Beta: {beta:.4f}")
        train_loss, train_ade = run_epoch(
            adapter, train_loader, device, optimizer, beta=beta, scale=scale
        )
        val_loss, val_ade = run_epoch(
            adapter, val_loader, device, scale=scale
        )
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_validation_predictions(
                adapter,
                val_loader,
                device,
                results_dir / "predictions",
                num_examples=50,
                scale=scale,
            )
            torch.save(adapter.model.state_dict(), model_path)
            metrics = {
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "train_ade": float(train_ade),
                "val_ade": float(val_ade),
            }
            with open(results_dir / "metrics.json", "w") as metrics_file:
                json.dump(metrics, metrics_file, indent=4)
            print(f"Saved new best model at epoch {epoch}")
