import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.metrics import accuracy_score, roc_curve, auc
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.loss import *
from src.config import Config

from src.discord_webhook import DiscordWebhook

# implementiamo a mano l'early stopping perche non esiste nativamente come in keras
# fermiamo il training se la loss in validazione non migliora per n epoche
class EarlyStopping:
    def __init__(self, patience=5, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta # miglioramento minimo richiesto
        self.counter = 0
        self.best_loss = float("inf") # inizializziamo la best loss a +infinito in modo che ci sia a prescindere un miglioramento nella prima epoca
        self.should_stop = False

    def step(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1 # se la val_loss non migliora aumentiamo il contatore
            if self.counter >= self.patience:
                self.should_stop = True # se per n epoche non c'e stato un miglioramento fermiamo il modello
        return self.should_stop


class Trainer:
    def __init__(self, model, cfg: Config, model_name: str, discord_webhook: DiscordWebhook | None=None):
        self.model = model.to(cfg.DEVICE)
        self.cfg = cfg
        self.model_name = model_name

        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=cfg.LR, weight_decay=1e-4
        ) # usiamo l'ottimizzatore Adam weight decay, che penalizza i pesi troppo grandi per evitare l'overfitting

        # usiamo un doppio scheduler per modificare il learning rate durante l'addestramento
        W = cfg.WARMUP_EPOCHS
        self.scheduler = optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[
                optim.lr_scheduler.LinearLR(self.optimizer, start_factor=0.1, end_factor=1.0, total_iters=W),
                optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=cfg.EPOCHS - W, eta_min=1e-6),
            ],
            milestones=[W]
        )

        self.use_amp = cfg.USE_AMP and str(cfg.DEVICE).startswith("cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # early stopping
        self.early_stopping = EarlyStopping(
            patience=cfg.ES_PATIENCE,
            min_delta=cfg.ES_MIN_DELTA
        )

        self.history = {"train_loss": [], "val_loss": []}
        self.best_val_loss = float("inf")

        self.discord_webhook = discord_webhook

    def _run_epoch(self, loader: DataLoader, train, desc):        
        self.model.train() if train else self.model.eval() # modalita
        total_loss = 0.0

        accum = self.cfg.ACCUM_STEPS
        if train:
            self.optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            for step, (image, mask, label) in enumerate(tqdm(loader, desc=desc, mininterval=10.0)):
                image = image.to(self.cfg.DEVICE, non_blocking=True)
                mask  = mask.to(self.cfg.DEVICE, non_blocking=True)
                label = label.to(self.cfg.DEVICE, non_blocking=True)

                with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                    seg_logits, cls_logits = self.model(image)
                loss = combined_loss(seg_logits.float(), mask, cls_logits.float(), label)

                if train:
                    group = min(accum, len(loader) - (step - step % accum))
                    self.scaler.scale(loss / group).backward()
                    if (step + 1) % accum == 0 or step + 1 == len(loader):
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad(set_to_none=True)

                total_loss += loss.item() * image.size(0)

        return total_loss / len(loader.dataset) # restituisce l'errore medio dell'epoca

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, resume_path: str = None):
        os.makedirs(self.cfg.CHECKPOINT_DIR, exist_ok=True)
        model_name = self.model_name
        history_path = os.path.join(self.cfg.CHECKPOINT_DIR, f"{model_name}_history.csv")
        start_epoch = 0

        # Ripristino da checkpoint se specificato
        if resume_path and os.path.exists(resume_path):
            ckpt = torch.load(resume_path, map_location=self.cfg.DEVICE)

            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                raw_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
                raw_model.load_state_dict(ckpt["model_state_dict"])
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])

                self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
                self.early_stopping.counter = ckpt.get("es_counter", 0)
                self.early_stopping.best_loss = ckpt.get("es_best_loss", self.best_val_loss)
                self.history = ckpt.get("history", {"train_loss": [], "val_loss": []})

                start_epoch = ckpt["epoch"] + 1
                print(f"[Trainer] Checkpoint completo ripristinato. Ripresa dall'epoca {start_epoch + 1}.")
            else:
                # Ripristino di emergenza da file con solo model.state_dict()
                raw_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
                raw_model.load_state_dict(ckpt)
                
                # Se esiste gia un CSV salvato precedentemente, ricarica la cronologia
                if os.path.exists(history_path):
                    old_df = pd.read_csv(history_path)
                    self.history["train_loss"] = old_df["train_loss"].tolist()
                    self.history["val_loss"] = old_df["val_loss"].tolist()
                    start_epoch = len(self.history["train_loss"])
                else:
                    start_epoch = 17

                for _ in range(start_epoch):
                    self.scheduler.step()

                print(f"[Trainer] Pesi ricaricati. Ripresa dall'epoca {start_epoch + 1}.")

        try:
            for epoch in range(start_epoch, self.cfg.EPOCHS):
                # per ogni epoca addestriamo e validiamo i risultati
                train_loss = self._run_epoch(
                    train_loader, train=True,
                    desc=f"[{model_name}] Epoch {epoch+1}/{self.cfg.EPOCHS} train"
                )
                val_loss = self._run_epoch(
                    val_loader, train=False,
                    desc=f"[{model_name}] Epoch {epoch+1}/{self.cfg.EPOCHS} val"
                )

                self.scheduler.step() # aggiorniamo il learning rate
                self.history["train_loss"].append(train_loss)
                self.history["val_loss"].append(val_loss)

                # stampiamo le metriche dell'epoca corrente
                print(
                    f"[{model_name}] Epoch {epoch+1}: "
                    f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f} | "
                    f"ES counter={self.early_stopping.counter}/{self.early_stopping.patience}"
                )

                should_stop = self.early_stopping.step(val_loss)
                raw_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model

                # 1. Salviamo il miglior checkpoint quando c'e stato un vero miglioramento
                if self.early_stopping.counter == 0:
                    self.best_val_loss = val_loss
                    ckpt_path = os.path.join(
                        self.cfg.CHECKPOINT_DIR, f"{model_name}_best.pt"
                    )
                    torch.save(raw_model.state_dict(), ckpt_path)
                    print(f"Checkpoint salvato (val_loss={val_loss:.4f})")

                # 2. Salvataggio stato completo dell'ultima epoca per il resume
                last_path = os.path.join(self.cfg.CHECKPOINT_DIR, f"{model_name}_last.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": raw_model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scheduler_state_dict": self.scheduler.state_dict(),
                    "best_val_loss": self.best_val_loss,
                    "es_counter": self.early_stopping.counter,
                    "es_best_loss": self.early_stopping.best_loss,
                    "history": self.history
                }, last_path)

                # 3. Salvataggio incrementale della history su CSV a ogni epoca
                pd.DataFrame(self.history).to_csv(history_path, index_label="epoch")

                # early stopping
                if should_stop:
                    msg = f"\n[Early Stopping] Nessun miglioramento per {self.early_stopping.patience} epoche.\nTraining fermato all'epoca {epoch+1}."
                    if self.discord_webhook:
                        self.discord_webhook.send_success(msg)
                    print(msg)
                    break

        finally:
            # Assicura la persistenza del CSV anche in caso di KeyboardInterrupt o crash
            if len(self.history["train_loss"]) > 0:
                pd.DataFrame(self.history).to_csv(history_path, index_label="epoch")
                print(f"[Trainer] History CSV aggiornata e salvata in: {history_path}")

        # ripristiniamo il modello migliore con il checkpoint
        best_ckpt = os.path.join(self.cfg.CHECKPOINT_DIR, f"{model_name}_best.pt")
        if os.path.exists(best_ckpt):
            raw_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
            raw_model.load_state_dict(torch.load(best_ckpt, map_location=self.cfg.DEVICE))
            msg = f"[Trainer] Miglior modello ripristinato da: {best_ckpt}"
            if self.discord_webhook:
                self.discord_webhook.send_success(msg)
            print(msg)

        return self.history