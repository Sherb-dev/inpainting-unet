#pyright: reportOptionalOperand = false

import os
from multiprocessing import Pool

import numpy as np
from PIL import Image
from tqdm import tqdm
import torchvision.transforms.functional as TF
import cv2
from functools import partial

from src.config import Config
from pathlib import Path
from src.dataset_builder import Dataset, DatasetBuilder   # al posto di MergedDatasetSplitter
from src.iimage import IImage

# SIZE, CACHE = Config.IMAGE_SIZE, Config.CACHE_DIR


def _save(img, path, interp, cfg: Config):
    img = TF.resize(img, (cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), interpolation=interp)
    tmp = path + ".tmp"
    img.save(tmp, format="PNG")      # PNG lossless, mai JPEG
    os.replace(tmp, path)            # scrittura atomica

# Stessa identica funzione implementata durante l'inpainting 
def _mask_border(maschera_binaria: np.array, dilatation_factor: float):
    # calcolo il margine come il 1% della dimensione maggiore dell'immagine
    altezza, larghezza = maschera_binaria.shape
    dimensione_riferimento = max(altezza, larghezza)
    margine = int(dimensione_riferimento * dilatation_factor) # in teoria 0.01 per bagel e 0.03 per il resto

    # Importante -> deve essere dispari e almeno 3x3
    kernel_size = max(3, (margine * 2) + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    new_maschera_binaria = cv2.dilate(maschera_binaria, kernel, iterations=1)
    return new_maschera_binaria

def _process(row, cfg: Config, downscale:bool):
    iid = row["image_id"]
    p = {k: os.path.join(cfg.CACHE_DIR, f"{iid}_{k}.png") for k in ("orig", "manip", "mask")}
    if all(os.path.exists(x) for x in p.values()):
        return 0                     # già presente

    B, N = TF.InterpolationMode.BILINEAR, TF.InterpolationMode.NEAREST

    orig_image = Image.open(row["orig_path"]).convert("RGB")
    mainp_image = Image.open(row["manip_path"]).convert("RGB")

    # Orig sarà sempre più piccola di manip
    if downscale and orig_image.size != mainp_image.size:
        w, h = orig_image.size
        mainp_image = mainp_image.resize((w, h), Image.Resampling.LANCZOS)

    _save(orig_image, p["orig"], B, cfg)
    _save(mainp_image, p["manip"], B, cfg)

    # stessa conversione che fa oggi InpaintingDataset
    if os.path.splitext(row["mask_path"])[1] == ".npy":
        mask_dil = _mask_border(np.load(row["mask_path"]), row.get("dilatation_factor", 0.03))
        mask = Image.fromarray((mask_dil * 255).astype(np.uint8)).convert("L")
        if cfg.CACHE_MATCH_MANIP_DIM:
            mask = IImage(mask).resize(2048).pil() # NB: aggiunge overhead durante la generazione della cache
    else:
        mask = Image.open(row["mask_path"]).convert("L")
    _save(mask, p["mask"], N, cfg)
    return 1


def build_cache(cfg: Config, datasets:list[Dataset], downscale:bool = False): 
    _process_with_cfg = partial(_process, cfg=cfg, downscale=downscale)   
    
    manifest = DatasetBuilder(datasets, cfg).run() # crea manifest_split.csv
    os.makedirs(cfg.CACHE_DIR, exist_ok=True)
    rows = manifest.to_dict("records")
    with Pool(min(16, os.cpu_count() // 2)) as pool: # prima era max, ma comporta troppo overhead sull'I/O
        done = list(tqdm(pool.imap_unordered(_process_with_cfg, rows, chunksize=32), total=len(rows)))
    print(f"Cache pronta: {sum(done)} nuove coppie, {len(rows) - sum(done)} già presenti.")