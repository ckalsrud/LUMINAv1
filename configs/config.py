import os
import torch

MODE = "ASD" # "ASD" or "ADHD"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 32
EPOCHS = 100

NUM_NODES = 111
HIDDEN_DIM = 48
NUM_LAYERS = 3
DROPOUT = 0.4

LR = 2e-4
WD = 1e-2
USE_MIXUP = True
MIXUP_ALPHA = 1.0

BASE_DATA_DIR = ""
CSV_BASE_DIR = os.path.join(BASE_DATA_DIR, f"{MODE.lower()}_fold")

# for the post-hoc analysis of what the model got wrong
ROUND2_SAVE_DIR = ""
ROUND2_CSV_DIR = ""

ASD_FEATURE_ROOT = "" #path to the actual asd data
ASD_PHENO_ROOT = "" #path to the pnenotypical data(usually csv) 

ADHD_FEATURE_ROOT = "" #path to the actual adhd data
ADHD_PHENO_ROOT = "" #path to the pnenotypical data(usually csv) 

ADHD_SITES = {
    'Peking_1': 1, 'Peking_2': 1, 'Peking_3': 1,
    'KKI': 3, 'NeuroIMAGE': 4, 'NYU': 5,
    'OHSU': 6, 'Pittsburgh': 7, 'WashU': 8
} # you may remove this setting if you're not using the data from ADHD-200 like us