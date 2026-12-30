# Base
import os
import torch
import random
import numpy as np
import pandas as pd
 
 # Torch
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader
import torch.nn as nn
 
# Custom Imports
from src.loss import *
from src.config import Config
from src.trainer import Trainer
from src.utils import Utils
from src.discord_webhook import DiscordWebhook

from src.unet import AttentionUNet, PlainUNet

from src.evaluator import Evaluator
from src.preprocessing import JointTransform, InpaintingDataset
from src.dataset_builder import Dataset
from build_cache import build_cache

import subprocess
import shutil

def get_gpu_vram_mib(gpu_index: int = 0) -> dict[str, float]:
    """Restituisce VRAM usata, libera e totale in MiB per la GPU indicata."""
    # 1. Prova con pynvml (consigliato: pip install nvidia-ml-py)
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            used_mib = info.used / (1024**2)
            free_mib = info.free / (1024**2)
            total_mib = info.total / (1024**2)
            return {
                "used_mib": round(used_mib, 2),
                "free_mib": round(free_mib, 2),
                "total_mib": round(total_mib, 2),
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass

    # 2. Fallback su nvidia-smi
    if shutil.which("nvidia-smi"):
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu_index),
                "--query-gpu=memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        used_str, free_str, total_str = [x.strip() for x in out.split(",")]
        return {
            "used_mib": round(float(used_str), 2),
            "free_mib": round(float(free_str), 2),
            "total_mib": round(float(total_str), 2),
        }

    raise RuntimeError("Né pynvml né nvidia-smi sono disponibili.")


def check_vram_occupied(threshold_used_mib: float = 449.0, gpu_index: int = 0):
    """Avvisa se la VRAM occupata supera threshold_used_mib."""
    vram = get_gpu_vram_mib(gpu_index=gpu_index)
    used = vram["used_mib"]
    free = vram["free_mib"]
    total = vram["total_mib"]

    if used > threshold_used_mib:
        raise RuntimeError(f"VRAM occupata: {used} MiB (> 449.0 MiB)")

 
def set_seed(seed: int, dett_mode = False):
    # Fissa tutti i semi random per rendere gli esperimenti riproducibili
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # per una riproducibilità elevata
    if dett_mode:
        # Massima riproducibilità (più lento):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        # Mantiene la GPU al massimo della velocità:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id):
    # Inizializza il generatore casuale di ciascun sottoprocesso worker
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# Con model intendiamo l'architettura (UNet classica o con attenzione)
def start_train(model_name: str, cfg: Config, model: nn.Module, disable_compression_test=False, resume=False):

    # ---------- IMPOSTAZIONE DEVICE E MULTI-GPU ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if torch.cuda.device_count() > 1:
        print(f"Utilizzo di {torch.cuda.device_count()} GPU abilitato.")
        model = nn.DataParallel(model)

    model = model.to(device)

    # Generatore PyTorch dedicato per il DataLoader (controlla lo shuffling del Sampler)
    g = torch.Generator()
    g.manual_seed(cfg.SEED)

    manifest = pd.read_csv(cfg.MANIFEST_OUT) # il manifest viene generato da build_cache.py

    # ---------- ADDESTRAMENTO ----------
    # trasformiamo le liste in oggetti dataset, ridimensioniamo immagini e maschere e nel caso di train=True facciamo data augmentation
    train_ds = InpaintingDataset(manifest, "train", JointTransform(cfg.IMAGE_SIZE, train=True, disable_compression_test=disable_compression_test), cache_dir=cfg.CACHE_DIR)
    val_ds = InpaintingDataset(manifest, "val", JointTransform(cfg.IMAGE_SIZE, train=False), cache_dir=cfg.CACHE_DIR)
    test_ds = InpaintingDataset(manifest, "test", JointTransform(cfg.IMAGE_SIZE, train=False), cache_dir=cfg.CACHE_DIR)


    # suddivisione in batch con shuffle solo nel training set
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=cfg.NUM_WORKERS > 0,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=cfg.NUM_WORKERS > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=cfg.NUM_WORKERS > 0,
    )

    resume_path = None
    if resume:
        resume_path = os.path.join(cfg.CHECKPOINT_DIR, f"{model_name}_last.pt")
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"Checkpoint non trovato: {resume_path}")

    Trainer(model=model, cfg=cfg, model_name=model_name).fit(
        train_loader, val_loader, resume_path=resume_path
    )


if __name__ == "__main__":

    check_vram_occupied()

    exp_name = "p_UNet_Att_exp_opt_btsz_24_img_sz_348"

    cfg = Config()
    set_seed(cfg.SEED) 
    cfg.CROP_TRAIN = False
   # cfg.CACHE_DIR = f"{Config.BASE_DIR}/dataset/cache_{exp_name}_{Config.IMAGE_SIZE}"
    cfg.CACHE_DIR = f"dataset/cache_bg_fk_sn_flux3_flux1fill_synt_{cfg.IMAGE_SIZE}"
    cfg.MANIFEST_OUT = f"{Config.BASE_DIR}/dataset/manifest_{exp_name}.csv"


    datasets = [
        Dataset("/workspace/Datasets/BAGEL", "/workspace/Datasets/BAGEL_flux1fill"),
        Dataset("/workspace/Datasets/BAGEL", "/workspace/Datasets/BAGEL_flux3"),
        
        Dataset("/workspace/Datasets/flux1-krea", "/workspace/Datasets/flux1krea_flux1fill"),
        Dataset("/workspace/Datasets/flux1-krea", "/workspace/Datasets/flux1-krea_flux3"),

        Dataset("/workspace/Datasets/SenseNovaU1", "/workspace/Datasets/SenseNovaU1_flux1fill"),
        Dataset("/workspace/Datasets/SenseNovaU1", "/workspace/Datasets/SenseNovaU1_flux3"),
    ]

    build_cache(cfg=cfg, datasets=datasets)
    
    start_train(
        model_name=exp_name,
        cfg=cfg,
        model=AttentionUNet(),
        disable_compression_test=True,
        resume=True
    )


    buf = Utils.plot_loss(model_name=exp_name, cfg=cfg)
    dwh = DiscordWebhook()
    dwh.send_image(e="Loss", img_buf=buf)
    

    exit(0)
    # CACHE CROSS
    cfg_cross_coco = Config()
    cfg_cross_coco.CROP_TRAIN = True
    cfg_cross_coco.CACHE_DIR = f"{BASE_DIR}/dataset/cache_cross_coco_crop_{IMAGE_SIZE}"
    cfg_cross_coco.MANIFEST_OUT = f"{BASE_DIR}/dataset/manifest_cross_coco_crop.csv"

    datasets = [
        Dataset("/workspace/Datasets/coco_2000", "/workspace/Datasets/coco_2000_flux3")
    ]

    build_cache(cfg=cfg_cross_coco, datasets=datasets)

    exit(0)

