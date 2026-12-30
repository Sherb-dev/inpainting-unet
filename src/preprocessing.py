# pyright: reportAssignmentType=false

import random
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
import pandas as pd


class JointTransform:
    def __init__(self, size, train=True, disable_compression_test: bool = False):
        self.size = size
        self.train = train
        self.disable_compression_test = disable_compression_test

    def __call__(self, image: Image.Image, mask: Image.Image):
        # 1. Resize iniziale
        image = TF.resize(
            image,
            (self.size, self.size),
            interpolation=TF.InterpolationMode.BILINEAR,
        )
        mask = TF.resize(
            mask,
            (self.size, self.size),
            interpolation=TF.InterpolationMode.NEAREST,
        )

        if self.train:
            # Flips geometrici sicuri (non introducono bordi neri)
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)

            # Simulazione perdita di risoluzione / compressione (SOLO sull'immagine)
            if random.random() > 0.5 and self.disable_compression_test == False:
                small_size = self.size // 2
                image = TF.resize(
                    image,
                    (small_size, small_size),
                    interpolation=TF.InterpolationMode.BILINEAR,
                )
                image = TF.resize(
                    image,
                    (self.size, self.size),
                    interpolation=TF.InterpolationMode.BILINEAR,
                )

            # Variazioni fotometriche (non toccano la maschera)
            image = TF.adjust_brightness(image, random.uniform(0.85, 1.15))
            image = TF.adjust_contrast(image, random.uniform(0.85, 1.15))
            image = TF.adjust_saturation(image, random.uniform(0.85, 1.15))
            image = TF.adjust_hue(image, random.uniform(-0.05, 0.05))

            if random.random() > 0.85:
                image = TF.rgb_to_grayscale(image, num_output_channels=3)

        # 2. Conversione a tensore
        image = TF.to_tensor(image)
        # Normalizzazione standard
        image = TF.normalize(
            image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

        mask = TF.to_tensor(mask)
        mask = (mask > 0.5).float()

        return image, mask


# usiamo questa classe per recuperare i file dal disco quando sono necessari, partendo dal manifest
class InpaintingDataset(Dataset):
    def __init__(
        self,
        manifest_df: pd.DataFrame,
        split,
        transform: JointTransform,
        cache_dir: str,
    ):
        # Legge solo dalla cache creata da build_cache (orig, manip e maschera generata a runtime)
        if not cache_dir:
            raise ValueError("InpaintingDataset richiede cache_dir: genera prima la cache con build_cache")

        self.rows = manifest_df[manifest_df["split"] == split].reset_index(
            drop=True
        )
        self.transform = transform
        self.cache_dir = cache_dir

        orig_idx = self.rows.drop_duplicates("orig_path").index
        self.samples = [(i, True) for i in range(len(self.rows))] + [(i, False) for i in orig_idx]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        i, is_manipulated = self.samples[idx]
        row = self.rows.iloc[i]
        # da iid = row["image_id"] in poi resta tutto uguale

        iid = row["image_id"]
        if is_manipulated:
            image = Image.open(f"{self.cache_dir}/{iid}_manip.png").convert("RGB")
            mask = Image.open(f"{self.cache_dir}/{iid}_mask.png").convert("L")
            label = 1.0
        else:
            image = Image.open(f"{self.cache_dir}/{iid}_orig.png").convert("RGB")
            mask = Image.new("L", image.size, 0)  # maschera nera per l'originale
            label = 0.0

        image, mask = (
            self.transform(image, mask)
        )  # passa l'immagine per il preprocessing e eventuale data augmentation
        return image, mask, torch.tensor(label, dtype=torch.float32)

    def orig_index(self, riga: int) -> int:
        path = self.rows.iloc[riga]["orig_path"]
        j = self.rows.index[self.rows["orig_path"] == path][0]
        return self.samples.index((j, False))
