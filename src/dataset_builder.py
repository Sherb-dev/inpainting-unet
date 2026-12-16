# pyright: reportOptionalSubscript=false
# pyright: reportPossiblyUnboundVariable=false
import glob
import os
import re
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

from src.config import Config

SPLITS = ("train", "val", "test")


class Dataset:
    """
    Una coppia (cartella originali, cartella manipolate) con le relative maschere.

    domain / inpainter: se non indicati si ricavano dal nome delle cartelle con Config.FOLDER_REGEX
    (es. "coco_pristine" -> domain "coco", "coco_flux3" -> inpainter "flux3").
    id_regex / mask_pattern: se non indicati si usano quelli di Config.
    mask_path_list: opzionale. Con None (default) le maschere non si cercano su disco e
    mask_path resta vuoto nel manifest: build_cache le genera a runtime da originale e manipolata.
    Se indicato, le maschere PNG vengono cercate lì con mask_pattern e devono esistere.
    """

    def __init__(
        self,
        original_images_path: str,
        manip_images_path: str,
        mask_path_list: Optional[str] = None,
        domain: Optional[str] = None,
        inpainter: Optional[str] = None,
        id_regex: Optional[str] = None,
        mask_pattern: Optional[str] = None,
    ):
        self.original_images_path = original_images_path
        self.manip_images_path = manip_images_path
        self.mask_path_list = mask_path_list
        self.domain = domain
        self.inpainter = inpainter
        self.id_regex = id_regex
        self.mask_pattern = mask_pattern

    def __iter__(self):
        yield self.original_images_path
        yield self.manip_images_path
        yield self.mask_path_list


class DatasetBuilder:
    """
    Crea un manifest unico dati n Dataset in input e assegna lo split per source_id.

    Colonne principali del manifest:
      source_id = "<domain>_<id>"             comune a tutte le versioni della stessa sorgente
      image_id  = "<domain>_<inpainter>_<id>" unico per riga (usato come nome dei file in cache)
      split     = train / val / test           assegnato al source_id

    Se nella cartella manip c'è un dataset.csv viene usato, con header:
    ["first_level_file", "original_class", "second_level_file", "prompt", "resolution", "dilatation_factor"]
    altrimenti le coppie si ricavano dai nomi dei file (stesso ID sorgente).
    """

    def __init__(self, datasets: list[Dataset], cfg: Config):
        self._dataset = datasets
        self._cfg = cfg

    # ------------------------------------------------------------------ nomi e ID

    def _cfg_get(self, name: str, default=None):
        return getattr(self._cfg, name, default)

    def _resolve_names(self, ds: Dataset) -> tuple[str, str]:
        """Restituisce (domain, inpainter) del Dataset, dichiarati o ricavati dalle cartelle."""
        folder_regex = re.compile(self._cfg_get("FOLDER_REGEX", r"^(?P<domain>.+)_(?P<inpainter>[^_]+)$"))

        domain = ds.domain
        if domain is None:
            name = Path(ds.original_images_path).name
            m = folder_regex.match(name)
            domain = m.group("domain") if m and "domain" in m.groupdict() else name

        inpainter = ds.inpainter
        if inpainter is None:
            name = Path(ds.manip_images_path).name
            m = folder_regex.match(name)
            inpainter = m.group("inpainter") if m and "inpainter" in m.groupdict() else name

        return str(domain), str(inpainter)

    @staticmethod
    def _extract_id(file_name: str, id_regex: "re.Pattern") -> Optional[str]:
        """Estrae l'ID sorgente dal nome del file: 0000_bagel.png -> 0000 (con la regex di default)."""
        stem = os.path.splitext(os.path.basename(file_name))[0]
        m = id_regex.match(stem)
        if not m:
            return None
        return m.group("id") if "id" in m.groupdict() else m.group(0)

    def _get_mask_info(
        self,
        file_name: str,
        masks_path: str,
        mask_pattern: str = "{id}.png",
        source_id: str = "",
    ):
        """
        Cerca la maschera PNG in masks_path con mask_pattern (glob). Segnaposto disponibili:
        {stem} nome dell'originale senza estensione, {id} ID sorgente.
        """
        base_name = os.path.splitext(file_name)[0]
        nome = mask_pattern.format(
            stem=glob.escape(base_name), id=glob.escape(source_id)
        )
        pattern_ricerca = os.path.join(glob.escape(masks_path), nome)
        matches = sorted(glob.glob(pattern_ricerca))

        if not matches:
            return "", "", ""

        mask_path = matches[0]
        mask_filename = os.path.basename(mask_path)
        nome_no_ext = os.path.splitext(mask_filename)[0]
        mask_class = nome_no_ext.split("_")[-1]

        return mask_filename, mask_class, mask_path

    # ------------------------------------------------------------------ coppie senza dataset.csv

    @staticmethod
    def _list_images(folder: str, extensions: Iterable[str]) -> list[str]:
        exts = tuple(e.lower() for e in extensions)
        return sorted(
            f for f in os.listdir(folder)
            if not f.startswith(".")
            and f.lower().endswith(exts)
            and os.path.isfile(os.path.join(folder, f))
        )

    def _create_fake_dataset(
        self,
        dataset_original_path: str,
        dataset_manip_path: str,
        id_regex: "re.Pattern",
        dilatation_factor: float = 0.03,
    ) -> pd.DataFrame:
        """
        Accoppia originali e manipolate per ID sorgente (nessun nome di inpainter nel codice):
        l'originale "0123.jpg" va con la manipolata il cui nome dà lo stesso ID ("0123_flux3.jpg").
        Le originali senza manipolata restano nel dataset con second_level_file vuoto e vengono
        segnalate come mancanti.
        """
        header = ["first_level_file", "second_level_file", "dilatation_factor"]
        extensions = self._cfg_get("IMAGE_EXTENSIONS", (".png", ".jpg", ".jpeg"))

        manip_by_id: dict[str, list[str]] = {}
        for f in self._list_images(dataset_manip_path, extensions):
            sid = self._extract_id(f, id_regex)
            if sid is not None:
                manip_by_id.setdefault(sid, []).append(f)

        ambigui = {k: v for k, v in manip_by_id.items() if len(v) > 1}
        if ambigui:
            esempi = list(ambigui.items())[:3]
            raise ValueError(
                f"[{Path(dataset_manip_path).name}] {len(ambigui)} ID con più di una manipolata "
                f"(es. {esempi}): rendi più specifica la id_regex o aggiungi un dataset.csv."
            )

        fake_csv = []
        for file in self._list_images(dataset_original_path, extensions):
            sid = self._extract_id(file, id_regex)
            fake_csv.append({
                "first_level_file": file,
                "second_level_file": manip_by_id.get(sid, [""])[0],
                "dilatation_factor": dilatation_factor,
            })

        # Se la lista è vuota, columns=header garantisce comunque un DataFrame con le colonne giuste
        return pd.DataFrame(fake_csv, columns=header)

    @staticmethod
    def _report_missing(missing: list, name: str):
        if missing:
            print(f"[{name}] ATTENZIONE: {len(missing)} file mancanti:")
            for m in missing[:5]:
                print(f"  - {m}")
            raise FileNotFoundError(f"[{name}] {len(missing)} file mancanti.")

    # ------------------------------------------------------------------ manifest

    def _init_manifest(self) -> pd.DataFrame:
        header = [
            "image_id", "source_id", "domain", "inpainter",
            "orig_path", "manip_path", "mask_path",
            "category_name", "target_prompt", "source",
        ]
        return pd.DataFrame(columns=header)

    def _pre_build_dataset(self, ds: Dataset) -> pd.DataFrame:
        dataset_original_path = ds.original_images_path
        dataset_manip_path = ds.manip_images_path
        dataset_masks_path = ds.mask_path_list
        mask_pattern = ds.mask_pattern or self._cfg_get("MASK_PATTERN", "{id}.png")
        id_regex = re.compile(ds.id_regex or self._cfg_get("ID_REGEX", r"^(?P<id>[^_]+)"))
        domain, inpainter = self._resolve_names(ds)

        csv_path = os.path.join(dataset_manip_path, "dataset.csv")
        if not os.path.exists(csv_path):
            print(f"  dataset.csv non trovato in {dataset_manip_path}: accoppio i file per ID sorgente")
            df = self._create_fake_dataset(dataset_original_path, dataset_manip_path, id_regex)
        else:
            df = pd.read_csv(csv_path)
        source_name = Path(dataset_original_path).name
        print(f"  domain={domain} | inpainter={inpainter}")

        rows, missing = [], []

        for _, r in df.iterrows():
            orig_filename = str(r["first_level_file"])
            manip_filename = "" if pd.isna(r["second_level_file"]) else str(r["second_level_file"])

            original_path = os.path.join(dataset_original_path, orig_filename)
            manip_path = os.path.join(dataset_manip_path, manip_filename) if manip_filename else ""
            sid = self._extract_id(orig_filename, id_regex)
            if sid is None:
                raise ValueError(f"[{source_name}] la id_regex non trova un ID in '{orig_filename}'")

            mask_path = ""
            if dataset_masks_path:
                _, _, mask_path = self._get_mask_info(
                    file_name=orig_filename,
                    masks_path=dataset_masks_path,
                    mask_pattern=mask_pattern,
                    source_id=sid,
                )

            # Verifica esistenza fisica
            if not manip_path or not os.path.exists(manip_path):
                missing.append(manip_path or f"Manipolata per {orig_filename}")
            if not os.path.exists(original_path):
                missing.append(original_path)
            if dataset_masks_path and (not mask_path or not os.path.exists(mask_path)):
                missing.append(mask_path or f"Mask for {orig_filename}")

            rows.append({
                "image_id": f"{domain}_{inpainter}_{sid}",
                "source_id": f"{domain}_{sid}",
                "domain": domain,
                "inpainter": inpainter,
                "orig_path": original_path,
                "manip_path": manip_path,
                "mask_path": mask_path,
                "category_name": r.get("original_class", ""),
                "target_prompt": r.get("prompt", ""),
                "source": source_name,
                "dilatation_factor": r.get("dilatation_factor", 0.03),
            })

        self._report_missing(missing, f"{domain}/{inpainter}")
        return pd.DataFrame(rows)

    def _build_dataset(self) -> pd.DataFrame:
        manifests_list = []
        totale = len(self._dataset)

        for i, ds in enumerate(self._dataset, start=1):
            print(f"+ [{i}/{totale}] Processo {Path(ds.original_images_path).name} -> {Path(ds.manip_images_path).name}")
            manifests_list.append(self._pre_build_dataset(ds))

        manifest = self._init_manifest()
        if manifests_list:
            manifest = pd.concat([manifest] + manifests_list, ignore_index=True)

        return manifest

    # ------------------------------------------------------------------ split

    def _strata_per_source(self, source_ids: np.ndarray, manifest: pd.DataFrame) -> Optional[np.ndarray]:
        col = self._cfg_get("STRATIFY_COL", "domain")
        if not col:
            return None
        if col not in manifest.columns:
            raise ValueError(f"STRATIFY_COL='{col}' non è una colonna del manifest")
        per_id = manifest.groupby("source_id")[col].nunique()
        if (per_id > 1).any():
            raise ValueError(f"STRATIFY_COL='{col}' deve essere costante per source_id")
        mapping = manifest.drop_duplicates("source_id").set_index("source_id")[col]
        return mapping.loc[source_ids].astype(str).to_numpy()

    def _compute_split(self, source_ids: Iterable[str], manifest: pd.DataFrame) -> pd.DataFrame:
        """
        Split deterministico: dipende solo dall'insieme degli ID (ordinati), dal seed e dalle frazioni,
        non dall'ordine o dal numero di righe del manifest. Se STRATIFY_COL è impostata, le frazioni
        sono rispettate all'interno di ogni gruppo (es. per dominio). Funziona con qualsiasi numero
        di ID, anche pochi (es. ID nuovi aggiunti a un file di split esistente).
        """
        tr, va, te = self._cfg.TRAIN_FRAC, self._cfg.VAL_FRAC, self._cfg.TEST_FRAC
        if not np.isclose(tr + va + te, 1.0):
            raise ValueError("TRAIN_FRAC + VAL_FRAC + TEST_FRAC deve essere 1")

        ids = np.array(sorted(set(source_ids)))
        strata = self._strata_per_source(ids, manifest)
        if strata is None:
            strata = np.zeros(len(ids), dtype=int)

        parts = []
        for stratum in sorted(set(strata)):
            group = ids[strata == stratum]
            rng = np.random.default_rng(self._cfg.SEED)
            group = group[rng.permutation(len(group))]
            n = len(group)
            n_train = int(round(tr * n))
            n_val = int(round(va * n))
            assign = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
            parts.append(pd.DataFrame({"source_id": group, "split": assign}))
        return pd.concat(parts, ignore_index=True).sort_values("source_id", ignore_index=True)

    def _read_split_file(self, path: str) -> pd.DataFrame:
        id_col = self._cfg_get("SPLIT_ID_COL", "source_id")
        split_col = self._cfg_get("SPLIT_COL", "split")
        df = pd.read_csv(path, dtype={id_col: str})
        for c in (id_col, split_col):
            if c not in df.columns:
                raise ValueError(f"Il file di split {path} non ha la colonna '{c}'")
        df = df[[id_col, split_col]].rename(columns={id_col: "source_id", split_col: "split"})
        if df["source_id"].duplicated().any():
            raise ValueError(f"Il file di split {path} contiene ID duplicati")
        bad = set(df["split"]) - set(SPLITS)
        if bad:
            raise ValueError(f"Il file di split {path} contiene valori non validi: {bad}")
        return df

    def _write_split_file(self, split_df: pd.DataFrame, path: str):
        id_col = self._cfg_get("SPLIT_ID_COL", "source_id")
        split_col = self._cfg_get("SPLIT_COL", "split")
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        split_df.rename(columns={"source_id": id_col, "split": split_col}).to_csv(path, index=False)

    def _get_split_table(self, manifest: pd.DataFrame) -> pd.DataFrame:
        """Tabella source_id -> split, letta da SPLIT_FILE se esiste, altrimenti calcolata (e salvata)."""
        ids = set(manifest["source_id"])
        path = self._cfg_get("SPLIT_FILE", None)

        if path is None:
            print("+ Split calcolato al volo (SPLIT_FILE=None)")
            return self._compute_split(ids, manifest)

        if not os.path.exists(path):
            split_df = self._compute_split(ids, manifest)
            self._write_split_file(split_df, path)
            print(f"+ File di split creato: {path} ({len(split_df)} source_id)")
            return split_df

        split_df = self._read_split_file(path)
        nuovi = ids - set(split_df["source_id"])
        print(f"+ File di split riusato: {path} ({len(split_df)} source_id)")
        if nuovi:
            if not self._cfg_get("SPLIT_ALLOW_NEW_IDS", False):
                raise ValueError(
                    f"{len(nuovi)} source_id non sono nel file di split {path} "
                    f"(es. {sorted(nuovi)[:5]}). Imposta SPLIT_ALLOW_NEW_IDS=True per aggiungerli."
                )
            extra = self._compute_split(nuovi, manifest[manifest["source_id"].isin(nuovi)])
            split_df = pd.concat([split_df, extra], ignore_index=True)
            self._write_split_file(split_df, path)
            print(f"+ Aggiunti {len(extra)} nuovi source_id al file di split")
        return split_df

    def _split_by_source_id(self, manifest: pd.DataFrame) -> pd.DataFrame:
        split_df = self._get_split_table(manifest)
        manifest = manifest.copy()
        manifest["split"] = manifest["source_id"].map(split_df.set_index("source_id")["split"])
        if manifest["split"].isna().any():
            raise ValueError("Alcune righe del manifest non hanno uno split assegnato")
        return manifest

    # ------------------------------------------------------------------ controlli

    @staticmethod
    def _verify_no_leakage(manifest: pd.DataFrame):
        """Tutte le versioni di una sorgente (originale + ogni inpainter) devono stare nello stesso split."""
        splits_per_id = manifest.groupby("source_id")["split"].nunique()
        leaking = splits_per_id[splits_per_id > 1]
        if len(leaking) > 0:
            raise ValueError(f"Leakage rilevato su {len(leaking)} source_id (es. {list(leaking.index[:5])}).")
        print("Verifica leakage: OK.")

    @staticmethod
    def verify_manifests(manifests: list[Union[str, pd.DataFrame]], id_col: str = "source_id"):
        """
        Controlla il leakage tra manifest diversi: ogni source_id deve avere lo stesso split ovunque.
        Accetta percorsi di CSV o DataFrame. Per manifest vecchi senza source_id si può passare
        id_col="image_id".
        """
        frames = []
        for i, m in enumerate(manifests):
            df = pd.read_csv(m) if isinstance(m, (str, os.PathLike)) else m
            if id_col not in df.columns or "split" not in df.columns:
                raise ValueError(f"Il manifest {i} non ha le colonne '{id_col}' e 'split'")
            frames.append(df[[id_col, "split"]].assign(manifest=str(m) if isinstance(m, (str, os.PathLike)) else i))
        all_rows = pd.concat(frames, ignore_index=True)
        n = all_rows.groupby(id_col)["split"].nunique()
        leaking = n[n > 1]
        if len(leaking):
            raise ValueError(
                f"Leakage tra manifest: {len(leaking)} {id_col} con split diversi (es. {list(leaking.index[:5])})."
            )
        print(f"Verifica leakage tra {len(manifests)} manifest: OK.")

    # ------------------------------------------------------------------ run

    def _undersample(self, manifest: pd.DataFrame, size: int) -> pd.DataFrame:
        """Tiene al massimo `size` source_id per source, con tutte le loro versioni (nessuna sorgente spezzata)."""
        keep = []
        for _, group in manifest.groupby("source"):
            ids = np.array(sorted(group["source_id"].unique()))
            n = min(size, len(ids))
            rng = np.random.default_rng(self._cfg.SEED)
            keep.extend(rng.choice(ids, size=n, replace=False))
        return manifest[manifest["source_id"].isin(set(keep))].reset_index(drop=True)

    def run(self) -> pd.DataFrame:
        print("=== MERGE E SPLIT DEL DATASET ===")

        print("\n[1/3] Costruzione manifest...")
        manifest = self._build_dataset()

        print("\n+ Controllo duplicati...")
        dupes = manifest["image_id"].duplicated()
        if dupes.any():
            print(manifest[dupes][["image_id", "domain", "inpainter"]].head().to_string())
            raise ValueError(
                f"{dupes.sum()} image_id duplicati: due Dataset hanno lo stesso domain e inpainter. "
                "Indica domain/inpainter nel Dataset per distinguerli."
            )

        # Undersampling bilanciato opzionale
        if getattr(self._cfg, "DATASET_SIZE", None) is not None:
            print(f"\n+ [UNDERSAMPLING] Riduzione a {self._cfg.DATASET_SIZE} source_id per source...")
            manifest = self._undersample(manifest, self._cfg.DATASET_SIZE)
            print(f" - {len(manifest)} coppie totali dopo undersampling")

        print("\n[2/3] Split dataset (per source_id)...")
        print(f"+ Split ratio: Train={self._cfg.TRAIN_FRAC} | Val={self._cfg.VAL_FRAC} | Test={self._cfg.TEST_FRAC}")
        manifest = self._split_by_source_id(manifest)
        self._verify_no_leakage(manifest)

        print("\n[3/3] Distribuzione per split:")
        dist = manifest.groupby(["split", "domain", "inpainter"]).size().unstack(["domain", "inpainter"], fill_value=0)
        print(dist)

        print("\nProporzioni relative per split:")
        print(dist.div(dist.sum(axis=1), axis=0).round(3))

        os.makedirs(os.path.dirname(self._cfg.MANIFEST_OUT), exist_ok=True)
        manifest.to_csv(self._cfg.MANIFEST_OUT, index=False)
        print(f"\n[COMPLETATO] Manifest salvato in: {self._cfg.MANIFEST_OUT}")

        return manifest
