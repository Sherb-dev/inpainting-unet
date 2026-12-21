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

import numpy as np
import zlib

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

def _sample_crop(mask, rng, min_frac, min_side, max_side, floor_side,
                 ar_min, ar_max, tries=50):
    """mask: (H, W) uint8 0/255. Ritorna (x, y, w, h, ok), o None se la maschera è vuota."""
    m = mask > 127
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return None
    H, W = m.shape
    ii = np.pad(m.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))  # integral image

    def frac(x, y, w, h):
        return (ii[y+h, x+w] - ii[y, x+w] - ii[y+h, x] + ii[y, x]) / (w * h)

    def draw_wh(s):
        r = np.exp(rng.uniform(np.log(ar_min), np.log(ar_max)))   # r = w/h
        w = int(np.clip(round(s * np.sqrt(r)), min(floor_side, W), W))
        h = int(np.clip(round(s / np.sqrt(r)), min(floor_side, H), H))
        return w, h

    for _ in range(tries):
        s = np.exp(rng.uniform(np.log(min_side), np.log(max_side)))
        w, h = draw_wh(s)
        k = rng.integers(len(ys))                                  # un pixel manipolato a caso,
        x = int(np.clip(xs[k] - rng.integers(0, w), 0, W - w))     # contenuto nel crop
        y = int(np.clip(ys[k] - rng.integers(0, h), 0, H - h))
        if frac(x, y, w, h) >= min_frac:
            return x, y, w, h, True

    # Fallback: maschera troppo piccola per il vincolo con s >= min_side.
    # Crop centrato sul baricentro, con area ridotta fino a floor_side.
    s = float(np.clip(np.sqrt(m.sum() / min_frac), floor_side, min_side))
    w, h = draw_wh(s)
    x = int(np.clip(xs.mean() - w / 2, 0, W - w))
    y = int(np.clip(ys.mean() - h / 2, 0, H - h))
    return x, y, w, h, bool(frac(x, y, w, h) >= min_frac)


def _process(row, cfg: Config):
    iid = row["image_id"]
    p = {k: os.path.join(cfg.CACHE_DIR, f"{iid}_{k}.png") for k in ("orig", "manip", "mask")}
    if all(os.path.exists(x) for x in p.values()):
        return 0, None                      # già presente

    B, N = TF.InterpolationMode.BILINEAR, TF.InterpolationMode.NEAREST

    orig_image = Image.open(row["orig_path"]).convert("RGB")
    manip_image = Image.open(row["manip_path"]).convert("RGB")
    orig_image, manip_image = _align(orig_image, manip_image, iid)

    # La maschera si genera dalla coppia pulita a risoluzione nativa, PRIMA del crop
    mask_np = MaskGenerator.generate_mask(orig_path=orig_image, manip_path=manip_image)

    # Random crop a scala e aspect ratio variabili: solo train, a risoluzione nativa.
    # Lo stesso riquadro viene applicato a orig, manip e maschera per mantenerli allineati.
    crop_ok = None
    if cfg.CROP_TRAIN: # and row["split"] == "train":
        rng = np.random.default_rng([cfg.SEED, zlib.crc32(iid.encode())])  # riproducibile nel Pool
        box = _sample_crop(
            mask_np, rng,
            cfg.CROP_MIN_FRAC, cfg.CROP_MIN_SIDE, cfg.CROP_MAX_SIDE, cfg.CROP_FLOOR_SIDE,
            cfg.CROP_AR_MIN, cfg.CROP_AR_MAX,
        )
        if box is not None:                 # None = maschera vuota: nessun crop
            x, y, w, h, crop_ok = box
            orig_image = orig_image.crop((x, y, x + w, y + h))
            manip_image = manip_image.crop((x, y, x + w, y + h))
            mask_np = mask_np[y:y + h, x:x + w]

    mask = Image.fromarray(mask_np).convert("L")

    # _save fa il resize a (IMAGE_SIZE, IMAGE_SIZE): il crop non quadrato viene deformato
    # come succede alle immagini intere in val/test.
    _save(orig_image, p["orig"], B, cfg)
    _save(manip_image, p["manip"], B, cfg)
    _save(mask, p["mask"], N, cfg)

    # Valore	Significato
    # (0, None)	coppia già in cache, niente da fare
    # (1, None)	elaborata senza crop (val/test, oppure maschera vuota)
    # (1, True)	crop eseguito, vincolo ≥10% rispettato
    # (1, False)	crop eseguito, ma anche il fallback resta sotto il 10%
    return 1, crop_ok



def build_cache(cfg: Config, datasets: list[Dataset]):
    _process_with_cfg = partial(_process, cfg=cfg)

    manifest = DatasetBuilder(datasets, cfg).run()  # crea manifest_split.csv
    os.makedirs(cfg.CACHE_DIR, exist_ok=True)
    rows = manifest.to_dict("records")
    with Pool(min(16, os.cpu_count() // 2)) as pool:
        results = list(tqdm(pool.imap_unordered(_process_with_cfg, rows, chunksize=32), total=len(rows)))
    n_new = sum(r[0] for r in results)
    n_fail = sum(1 for r in results if r[1] is False)
    print(f"Cache pronta: {n_new} nuove coppie, {len(rows) - n_new} già presenti. "
          f"Crop sotto soglia (fallback non riuscito): {n_fail}")
