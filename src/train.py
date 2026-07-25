"""Train the demand model: AMP (CUDA), clipping, LR schedule, early stopping.

Reads features.parquet + artifacts.json, trains with MSE on the log1p target,
logs to TensorBoard, and keeps the best-validation checkpoint at
<models_dir>/best_model.pt along with a loss history at
<models_dir>/history.json (consumed by evaluate.py for loss curves).

Run:
    python -m src.train [--config configs/config.yaml]
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.dataset import build_datasets, make_loaders
from src.model import build_model
from src.utils import get_logger, load_config, resolve_path, set_seed, get_device

logger = get_logger(__name__)


class Trainer:
    """Config-driven training loop with early stopping and checkpointing."""

    def __init__(
        self,
        config: dict[str, Any],
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
    ) -> None:
        self.config = config
        tcfg = config["training"]
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(tcfg["learning_rate"]),
            weight_decay=float(tcfg["weight_decay"]),
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=float(tcfg["scheduler_factor"]),
            patience=int(tcfg["scheduler_patience"]),
        )
        self.grad_clip = float(tcfg["grad_clip"])
        self.epochs = int(tcfg["epochs"])
        self.patience = int(tcfg["early_stopping_patience"])
        # mixed precision only where it is stable — CUDA
        self.use_amp = device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.checkpoint_path = resolve_path(config["paths"]["models_dir"], mkdir=True) / "best_model.pt"
        self.writer = SummaryWriter(
            resolve_path(config["paths"]["tensorboard_dir"], mkdir=True)
            / time.strftime("%Y%m%d-%H%M%S")
        )

    def _forward_loss(self, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
        x_num, x_cat, y = (t.to(self.device, non_blocking=True) for t in batch)
        with torch.autocast("cuda", enabled=self.use_amp):
            pred = self.model(x_num, x_cat)
            return self.criterion(pred, y)

    def train_epoch(self) -> float:
        """One pass over the (sub-sampled) training loader; mean loss."""
        self.model.train()
        total, n = 0.0, 0
        for batch in self.train_loader:
            self.optimizer.zero_grad(set_to_none=True)
            loss = self._forward_loss(batch)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            bs = batch[2].shape[0]
            total += loss.item() * bs
            n += bs
        return total / n

    @torch.no_grad()
    def validate(self) -> float:
        """Mean loss over the full validation set."""
        self.model.eval()
        total, n = 0.0, 0
        for batch in self.val_loader:
            loss = self._forward_loss(batch)
            bs = batch[2].shape[0]
            total += loss.item() * bs
            n += bs
        return total / n

    def fit(self) -> list[dict[str, float]]:
        """Train until early stopping or epoch budget; returns loss history."""
        best_val, bad_epochs = float("inf"), 0
        history: list[dict[str, float]] = []
        for epoch in range(1, self.epochs + 1):
            start = time.time()
            train_loss = self.train_epoch()
            val_loss = self.validate()
            self.scheduler.step(val_loss)
            lr = self.optimizer.param_groups[0]["lr"]

            self.writer.add_scalar("loss/train", train_loss, epoch)
            self.writer.add_scalar("loss/val", val_loss, epoch)
            self.writer.add_scalar("lr", lr, epoch)
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr})
            logger.info(
                "epoch %02d | train %.4f | val %.4f | lr %.2e | %.0fs",
                epoch, train_loss, val_loss, lr, time.time() - start,
            )

            if val_loss < best_val:
                best_val, bad_epochs = val_loss, 0
                torch.save(
                    {
                        "model_state": self.model.state_dict(),
                        "config": self.config,
                        "epoch": epoch,
                        "val_loss": val_loss,
                    },
                    self.checkpoint_path,
                )
                logger.info("  saved best checkpoint (val %.4f)", val_loss)
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    logger.info("early stopping after %d epochs without improvement", bad_epochs)
                    break

        self.writer.close()
        history_path = self.checkpoint_path.parent / "history.json"
        history_path.write_text(json.dumps(history, indent=2))
        logger.info("best val loss %.4f | history -> %s", best_val, history_path)
        return history


def main() -> None:
    """CLI entry point: load data, build everything from config, train."""
    parser = argparse.ArgumentParser(description="Train the demand model")
    parser.add_argument("--config", default="configs/config.yaml", help="path to config YAML")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(int(config["seed"]))
    device = get_device()
    logger.info("device: %s", device)

    models_dir = resolve_path(config["paths"]["models_dir"])
    artifacts = json.loads((models_dir / "artifacts.json").read_text())
    features = pd.read_parquet(
        resolve_path(config["data"]["processed_dir"]) / "features.parquet"
    )

    train_ds, val_ds, _ = build_datasets(features, config, artifacts)
    del features
    train_loader, val_loader = make_loaders(train_ds, val_ds, config, device)
    model = build_model(config, artifacts)
    logger.info("model: %s | %d parameters", type(model).__name__,
                sum(p.numel() for p in model.parameters()))

    Trainer(config, model, train_loader, val_loader, device).fit()


if __name__ == "__main__":
    main()
