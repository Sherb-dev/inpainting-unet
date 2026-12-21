# ==============================================================================
# CONFIGURAZIONE E RIPRODUCIBILITÀ
# ==============================================================================
import torch
from pathlib import Path
from dataclasses import dataclass

@dataclass
class Config:
    BASE_DIR = Path(__file__).resolve().parent.parent # punta all directory base

    # -- TEST ---
    DATA_DIR = None

    # --- Percorsi output ---
    MANIFEST_OUT = f"{BASE_DIR}/dataset/manifest_split.csv"
    CHECKPOINT_DIR = f"{BASE_DIR}/outputs/checkpoints"
    FIGURES_DIR = f"{BASE_DIR}/outputs/figures"

    # --- Undersampling ----
    DATASET_SIZE = None # None per non eseguirlo, il seed di sampling utilizzato è su varie


    # --- Split ---
    TRAIN_FRAC = 0.80
    VAL_FRAC = 0.10
    TEST_FRAC = 0.10

    # Lo split è assegnato al source_id (= "<domain>_<id>"), quindi tutte le versioni di una
    # stessa immagine sorgente (originale + ogni inpainter) finiscono nello stesso split.
    # SPLIT_FILE:
    #   path inesistente -> split calcolato una volta e salvato lì
    #   path esistente   -> split letto dal file e riusato (stesso split per ogni manifest)
    #   None             -> split calcolato al volo (deterministico, ma dipende dall'insieme di ID
    #                       del manifest: manifest con ID diversi possono dare split diversi)
    SPLIT_FILE = f"{BASE_DIR}/dataset/splits.csv"
    SPLIT_ID_COL = "source_id"   # nome della colonna con l'ID nel file di split
    SPLIT_COL = "split"          # nome della colonna con train/val/test nel file di split
    SPLIT_ALLOW_NEW_IDS = True   # ID assenti dal file: True = splittati e aggiunti al file
                                 # (gli ID già presenti non cambiano mai split), False = errore
    STRATIFY_COL = "domain"      # colonna del manifest per lo split stratificato (None = nessuna)

    # --- Struttura del dataset (tutto sovrascrivibile per singolo Dataset) ---
    # Regex applicata al nome del file originale (senza estensione): il gruppo "id" è l'ID sorgente.
    # Default: "0123.jpg" -> 0123, "0123_qualcosa.jpg" -> 0123
    ID_REGEX = r"^(?P<id>[^_]+)"
    # Regex applicata al nome delle cartelle per ricavare dominio e inpainter quando non sono
    # dichiarati nel Dataset. Default: "coco_pristine" -> domain=coco, "coco_flux3" -> inpainter=flux3.
    # Se la regex non combacia si usa il nome intero della cartella.
    FOLDER_REGEX = r"^(?P<domain>.+)_(?P<inpainter>[^_]+)$"
    IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


    # --- Preprocessing ---
    IMAGE_SIZE = 256
    CACHE_DIR = f"{BASE_DIR}/dataset/cache_{IMAGE_SIZE}"
    CACHE_MATCH_MANIP_DIM = False # serve per fare l'upscale delle immagini originali affinche abbiamo le stesse dimensioni di quelle manipolate, richiede più tempo per la generazione della cache


    # --- Training ---
    BATCH_SIZE = 48
    EPOCHS = 80            # era 60
    LR = 1e-4
    BASE_CHANNELS = 64
    NUM_WORKERS = 1        # era 0 (con due processi in parallelo, controlla nproc)
    WARMUP_EPOCHS = 5
    USE_AMP = True         
    

    # --- Early Stopping ---
    ES_PATIENCE  = 14    # usiamo un numeri alti in quanto con il cosine il lr scende lentamente
    ES_MIN_DELTA = 1e-3 # miglioramento minimo considerato significativo


    # --- Post-processing ---
    # + THRESHOLD
    SEG_THRESHOLD = 0.15 # Threshold di segmentazione, usato per la IoU
    CLS_THRESHOLD = 0.5 # Threshold di classificazione binaria 0.5

    # + MORFOLOGICO
    CLOSE_SIZE = 7
    MIN_AREA = 200
    # # # # # # # # # # # # # # 

    # --- Test Random Crop --- 
        # --- Random crop (solo train, a risoluzione nativa, prima del resize) ---
    CROP_TRAIN = True
    CROP_MIN_FRAC = 0.10    # frazione minima di pixel manipolati sull'area del crop
    CROP_TRAIN = True
    CROP_MIN_SIDE = 400     # media geometrica sqrt(w*h)
    CROP_MAX_SIDE = 640
    CROP_FLOOR_SIDE = 400    # lato minimo assoluto (per ciascun asse) nel fallback
    CROP_AR_MIN = 9 / 16    # w/h minimo
    CROP_AR_MAX = 16 / 9    # w/h massimo


    # --- Varie ---
    SEED = 42 # Influenza tutto ciò che ha bisogno di un seed
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    # # # # # # # # 

    # METODI INCAPSULATI
    def set_new_data(self, new_data_dir:str, csv_name:str):
        import os
        self.DATA_DIR = new_data_dir
        self.CSV_PATH = os.path.join(new_data_dir, csv_name)

    def print_paths(self):
        print(self.DATA_DIR)
        print(self.CSV_PATH)