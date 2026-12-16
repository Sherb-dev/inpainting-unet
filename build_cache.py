#pyright: reportOptionalOperand = false

import os
from functools import partial
from multiprocessing import Pool

import cv2
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm

from src.config import Config
from src.dataset_builder import Dataset, DatasetBuilder
from src.utils import MaskGenerator, Utils

cv2.setNumThreads(0)  # evita che ogni worker del Pool apra altri thread OpenCV


def _save(img, path, interp, cfg: Config):
    img = TF.resize(img, (cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), interpolation=interp)
    tmp = path + ".tmp"
    img.save(tmp, format="PNG")      # PNG lossless, mai JPEG
    os.replace(tmp, path)            # scrittura atomica


def _align(orig, manip, iid):
    # Se la manipolata è più piccola (es. SenseNovaU1) è stata generata a metà
    # risoluzione: replico sull'originale la stessa operazione
    if orig.width > manip.width and orig.height > manip.height:
        orig = Utils.uniform_resize(orig, target_size=(orig.width // 2, orig.height // 2))

    # Qualsiasi altra differenza di dimensioni non è prevista dal dataset
    if orig.size != manip.size:
        raise ValueError(f"[{iid}] Dimensioni incompatibili: orig {orig.size}, manip {manip.size}")

    return orig, manip


def _process(row, cfg: Config):
    iid = row["image_id"]
    p = {k: os.path.join(cfg.CACHE_DIR, f"{iid}_{k}.png") for k in ("orig", "manip", "mask")}
    if all(os.path.exists(x) for x in p.values()):
        return 0                     # già presente

    B, N = TF.InterpolationMode.BILINEAR, TF.InterpolationMode.NEAREST

    orig_image = Image.open(row["orig_path"]).convert("RGB")
    manip_image = Image.open(row["manip_path"]).convert("RGB")

    orig_image, manip_image = _align(orig_image, manip_image, iid)

    # La maschera viene generata sul momento e salvata nella cache
    mask = Image.fromarray(
        MaskGenerator.generate_mask(orig_path=orig_image, manip_path=manip_image)
    ).convert("L")

    _save(orig_image, p["orig"], B, cfg)
    _save(manip_image, p["manip"], B, cfg)
    _save(mask, p["mask"], N, cfg)
    return 1


def build_cache(cfg: Config, datasets: list[Dataset]):
    _process_with_cfg = partial(_process, cfg=cfg)

    manifest = DatasetBuilder(datasets, cfg).run()  # crea manifest_split.csv
    os.makedirs(cfg.CACHE_DIR, exist_ok=True)
    rows = manifest.to_dict("records")
    with Pool(min(16, os.cpu_count() // 2)) as pool:  # prima era max, ma comporta troppo overhead sull'I/O
        done = list(tqdm(pool.imap_unordered(_process_with_cfg, rows, chunksize=32), total=len(rows)))
    print(f"Cache pronta: {sum(done)} nuove coppie, {len(rows) - sum(done)} già presenti.")
