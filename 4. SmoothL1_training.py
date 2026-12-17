#!/usr/bin/env python
# coding: utf-8

import os
import copy
import random
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ============================================================
# PATHS
# ============================================================

DATA_DIR = "/scratch/lustre/home/soda1451/Vit/Clean_traindataset"


SAVE_DIR = os.path.join(
    DATA_DIR,
    "Loss_attention_unet_huber_results_256"
)

os.makedirs(SAVE_DIR, exist_ok=True)

MODEL_SAVE_PATH = os.path.join(
    SAVE_DIR,
    "attention_unet_huber_best_weights.pth"
)

CHECKPOINT_SAVE_PATH = os.path.join(
    SAVE_DIR,
    "attention_unet_huber_best_checkpoint.pth"
)

FINAL_MODEL_SAVE_PATH = os.path.join(
    SAVE_DIR,
    "attention_unet_huber_final_epoch_weights.pth"
)

FINAL_CHECKPOINT_SAVE_PATH = os.path.join(
    SAVE_DIR,
    "attention_unet_huber_final_epoch_checkpoint.pth"
)

HISTORY_SAVE_PATH = os.path.join(
    SAVE_DIR,
    "training_history.npy"
)

Y_MINMAX_PATH = os.path.join(
    SAVE_DIR,
    "train_y_minmax.npy"
)


# ============================================================
# REPRODUCIBILITY / SETTINGS
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 32
NUM_EPOCHS = 50

LR = 5e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4

TIME_MIN = 100.0
TIME_MAX = 1000.0

RHO_REFERENCE = 0.025

RAW_METRIC_THRESHOLD = 0.01
RAW_LOSS_MASK_THRESHOLD = 0.01


# ============================================================
# HUBER LOSS SETTINGS
# ============================================================

HUBER_BETA = 0.02

TUMOR_WEIGHT = 50.0
LOCATION_WEIGHT = 5.0


print("Using device:", DEVICE)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

print("\nLoss configuration:")
print("Regression loss : Weighted Huber")
print("Huber beta      :", HUBER_BETA)
print("Tumor weight    :", TUMOR_WEIGHT)
print("Location weight :", LOCATION_WEIGHT)


# ============================================================
# LOAD CLEANED DATASET
# ============================================================

X_img_all = np.load(
    os.path.join(
        DATA_DIR,
        "X_img_train_cleaned.npy"
    ),
    mmap_mode="r"
)

X_params_all = np.load(
    os.path.join(
        DATA_DIR,
        "X_params_train_cleaned.npy"
    ),
    mmap_mode="r"
)

Y_all = np.load(
    os.path.join(
        DATA_DIR,
        "Y_train_cleaned.npy"
    ),
    mmap_mode="r"
)

case_ids_all = np.load(
    os.path.join(
        DATA_DIR,
        "case_ids_train_cleaned.npy"
    ),
    mmap_mode="r"
)

patient_ids_all = np.load(
    os.path.join(
        DATA_DIR,
        "patient_ids_train_cleaned.npy"
    ),
    mmap_mode="r"
)


TRAIN_IDX_PATH = os.path.join(
    DATA_DIR,
    "train_idx.npy"
)

VAL_IDX_PATH = os.path.join(
    DATA_DIR,
    "val_idx.npy"
)


if not os.path.exists(TRAIN_IDX_PATH):
    raise FileNotFoundError(
        f"Missing {TRAIN_IDX_PATH}"
    )

if not os.path.exists(VAL_IDX_PATH):
    raise FileNotFoundError(
        f"Missing {VAL_IDX_PATH}"
    )


train_idx = np.load(TRAIN_IDX_PATH)
val_idx = np.load(VAL_IDX_PATH)


# ============================================================
# VERIFY DATASET
# ============================================================

print("\nLoaded dataset:")

print(
    "X_img      :",
    X_img_all.shape,
    X_img_all.dtype
)

print(
    "X_params   :",
    X_params_all.shape,
    X_params_all.dtype
)

print(
    "Y          :",
    Y_all.shape,
    Y_all.dtype
)

print(
    "case_ids   :",
    case_ids_all.shape,
    case_ids_all.dtype
)

print(
    "patient_ids:",
    patient_ids_all.shape,
    patient_ids_all.dtype
)

print(
    "train_idx  :",
    train_idx.shape
)

print(
    "val_idx    :",
    val_idx.shape
)


N = len(X_params_all)


if X_img_all.ndim != 3:
    raise ValueError(
        f"Expected X_img shape (N,H,W), "
        f"found {X_img_all.shape}"
    )

if Y_all.ndim != 3:
    raise ValueError(
        f"Expected Y shape (N,H,W), "
        f"found {Y_all.shape}"
    )

if (
    X_params_all.ndim != 2
    or
    X_params_all.shape[1] != 4
):
    raise ValueError(
        f"Expected X_params shape (N,4), "
        f"found {X_params_all.shape}"
    )

if X_img_all.shape != Y_all.shape:
    raise ValueError(
        "X_img and Y shapes do not match."
    )

if not (
    len(X_img_all)
    == len(Y_all)
    == len(X_params_all)
    == len(case_ids_all)
    == len(patient_ids_all)
):
    raise ValueError(
        "Dataset arrays have different "
        "numbers of samples."
    )


if (
    np.any(train_idx < 0)
    or
    np.any(train_idx >= N)
):
    raise ValueError(
        "train_idx contains invalid indices."
    )


if (
    np.any(val_idx < 0)
    or
    np.any(val_idx >= N)
):
    raise ValueError(
        "val_idx contains invalid indices."
    )


index_overlap = np.intersect1d(
    train_idx,
    val_idx
)

if len(index_overlap) != 0:
    raise ValueError(
        f"Train/validation index overlap: "
        f"{len(index_overlap)}"
    )


H = X_img_all.shape[1]
W = X_img_all.shape[2]

print(
    "\nImage size:",
    H,
    W
)

if (H, W) != (256, 256):
    raise ValueError(
        f"Expected 256x256 data, "
        f"found {(H, W)}"
    )


# ============================================================
# VERIFY PATIENT-WISE SPLIT
# ============================================================

train_patients = set(
    patient_ids_all[
        train_idx
    ].tolist()
)

val_patients = set(
    patient_ids_all[
        val_idx
    ].tolist()
)

patient_overlap = (
    train_patients.intersection(
        val_patients
    )
)


train_cases = set(
    case_ids_all[
        train_idx
    ].tolist()
)

val_cases = set(
    case_ids_all[
        val_idx
    ].tolist()
)

case_overlap = (
    train_cases.intersection(
        val_cases
    )
)


print("\nSplit verification:")

print(
    "Train samples      :",
    len(train_idx)
)

print(
    "Validation samples :",
    len(val_idx)
)

print(
    "Train patients     :",
    len(train_patients)
)

print(
    "Validation patients:",
    len(val_patients)
)

print(
    "Patient overlap    :",
    len(patient_overlap)
)

print(
    "Case overlap       :",
    len(case_overlap)
)


if len(patient_overlap) != 0:
    raise ValueError(
        "Patient leakage detected."
    )


# ============================================================
# CHECK INITIAL IMAGE RANGE
# ============================================================

sample_check_idx = np.unique(
    np.linspace(
        0,
        N - 1,
        num=min(128, N),
        dtype=np.int64
    )
)

x_check = np.asarray(
    X_img_all[
        sample_check_idx
    ],
    dtype=np.float32
)


print("\nX_img sampled range:")

print(
    "min:",
    float(x_check.min())
)

print(
    "max:",
    float(x_check.max())
)


if (
    x_check.min() < -1e-6
    or
    x_check.max() > 1.0 + 1e-6
):
    raise ValueError(
        "X_img is not in [0,1]."
    )


# ============================================================
# TARGET NORMALIZATION USING TRAINING SPLIT ONLY
# ============================================================

def compute_train_y_minmax(
    y_memmap,
    train_indices,
    save_path,
    chunk_size=64
):

    train_mask = np.zeros(
        len(y_memmap),
        dtype=bool
    )

    train_mask[
        train_indices
    ] = True

    y_min = np.inf
    y_max = -np.inf


    for start in range(
        0,
        len(y_memmap),
        chunk_size
    ):

        end = min(
            start + chunk_size,
            len(y_memmap)
        )

        local_mask = train_mask[
            start:end
        ]

        if not np.any(local_mask):
            continue


        block = np.asarray(
            y_memmap[
                start:end
            ],
            dtype=np.float32
        )[local_mask]


        y_min = min(
            y_min,
            float(
                np.min(block)
            )
        )

        y_max = max(
            y_max,
            float(
                np.max(block)
            )
        )


    if (
        not np.isfinite(y_min)
        or
        not np.isfinite(y_max)
    ):
        raise RuntimeError(
            "Invalid Y min/max."
        )


    np.save(
        save_path,
        np.array(
            [
                y_min,
                y_max
            ],
            dtype=np.float32
        )
    )


    return (
        y_min,
        y_max
    )


if os.path.exists(
    Y_MINMAX_PATH
):

    train_y_minmax = np.load(
        Y_MINMAX_PATH
    )

    Y_MIN = float(
        train_y_minmax[0]
    )

    Y_MAX = float(
        train_y_minmax[1]
    )

    print(
        "\nLoaded existing training "
        "Y normalization:"
    )

else:

    print(
        "\nComputing Y_MIN/Y_MAX "
        "from training samples only..."
    )

    Y_MIN, Y_MAX = compute_train_y_minmax(
        Y_all,
        train_idx,
        Y_MINMAX_PATH
    )

    print(
        "Saved training "
        "Y normalization:"
    )


print(
    "Y_MIN:",
    Y_MIN
)

print(
    "Y_MAX:",
    Y_MAX
)


if Y_MAX <= Y_MIN:
    raise ValueError(
        "Invalid Y normalization range."
    )


Y_RANGE = (
    Y_MAX - Y_MIN
)


METRIC_THRESHOLD_NORM = np.clip(
    (
        RAW_METRIC_THRESHOLD
        -
        Y_MIN
    )
    /
    Y_RANGE,
    0.0,
    1.0
)


LOSS_MASK_THRESHOLD_NORM = np.clip(
    (
        RAW_LOSS_MASK_THRESHOLD
        -
        Y_MIN
    )
    /
    Y_RANGE,
    0.0,
    1.0
)


print("\nThresholds:")

print(
    f"Metric threshold: "
    f"raw={RAW_METRIC_THRESHOLD} "
    f"-> normalized="
    f"{METRIC_THRESHOLD_NORM:.8f}"
)

print(
    f"Loss-mask threshold: "
    f"raw={RAW_LOSS_MASK_THRESHOLD} "
    f"-> normalized="
    f"{LOSS_MASK_THRESHOLD_NORM:.8f}"
)


# ============================================================
# INPUT MAP FUNCTIONS
# ============================================================

def make_location_map(
    x,
    y,
    h,
    w
):

    loc_map = np.zeros(
        (h, w),
        dtype=np.float32
    )

    xi = int(
        round(
            float(x)
        )
    )

    yi = int(
        round(
            float(y)
        )
    )


    if not (
        0 <= xi < w
        and
        0 <= yi < h
    ):
        raise ValueError(
            f"Location ({x},{y}) "
            f"is outside image."
        )


    loc_map[
        yi,
        xi
    ] = 1.0

    return loc_map


def make_time_map(
    t,
    h,
    w
):

    t_norm = (
        float(t)
        -
        TIME_MIN
    ) / (
        TIME_MAX
        -
        TIME_MIN
        +
        1e-8
    )

    t_norm = np.clip(
        t_norm,
        0.0,
        1.0
    )

    return np.full(
        (h, w),
        t_norm,
        dtype=np.float32
    )


def make_rho_map(
    rho,
    h,
    w
):

    rho_norm = (
        float(rho)
        /
        RHO_REFERENCE
    )

    return np.full(
        (h, w),
        rho_norm,
        dtype=np.float32
    )


# ============================================================
# DATASET CLASS
# ============================================================

class TumorGrowthDataset(Dataset):

    def __init__(
        self,
        init_imgs,
        targets,
        params,
        indices,
        y_min,
        y_max
    ):

        self.init_imgs = init_imgs
        self.targets = targets
        self.params = params

        self.indices = np.asarray(
            indices,
            dtype=np.int64
        )

        self.y_min = float(y_min)
        self.y_max = float(y_max)

        self.y_range = (
            self.y_max
            -
            self.y_min
        )

        self.h = init_imgs.shape[1]
        self.w = init_imgs.shape[2]


        subset_params = np.asarray(
            self.params[
                self.indices
            ],
            dtype=np.float32
        )


        unique_locations = np.unique(
            subset_params[
                :,
                :2
            ],
            axis=0
        )

        unique_times = np.unique(
            subset_params[
                :,
                3
            ]
        )

        unique_rhos = np.unique(
            subset_params[
                :,
                2
            ]
        )


        self.location_cache = {}

        for x, y in unique_locations:

            key = (
                float(x),
                float(y)
            )

            self.location_cache[
                key
            ] = make_location_map(
                x,
                y,
                self.h,
                self.w
            )


        self.time_cache = {}

        for t in unique_times:

            key = float(t)

            self.time_cache[
                key
            ] = make_time_map(
                t,
                self.h,
                self.w
            )


        self.rho_cache = {}

        for rho in unique_rhos:

            key = float(rho)

            self.rho_cache[
                key
            ] = make_rho_map(
                rho,
                self.h,
                self.w
            )


        print(
            f"Dataset cache: "
            f"{len(self.location_cache)} locations, "
            f"{len(self.time_cache)} times, "
            f"{len(self.rho_cache)} rho values"
        )


    def __len__(self):

        return len(
            self.indices
        )


    def __getitem__(
        self,
        i
    ):

        idx = int(
            self.indices[i]
        )


        x, y, rho, t = (
            self.params[
                idx
            ]
        )


        init_img = np.asarray(
            self.init_imgs[
                idx
            ],
            dtype=np.float32
        )


        target_raw = np.asarray(
            self.targets[
                idx
            ],
            dtype=np.float32
        )


        target = (
            target_raw
            -
            self.y_min
        ) / (
            self.y_range
            +
            1e-8
        )


        target = np.clip(
            target,
            0.0,
            1.0
        ).astype(
            np.float32
        )


        loc_map = (
            self.location_cache[
                (
                    float(x),
                    float(y)
                )
            ]
        )


        time_map = (
            self.time_cache[
                float(t)
            ]
        )


        rho_map = (
            self.rho_cache[
                float(rho)
            ]
        )


        inp = np.stack(
            [
                init_img,
                loc_map,
                time_map,
                rho_map
            ],
            axis=0
        ).astype(
            np.float32
        )


        target = target[
            None,
            :,
            :
        ]


        return (
            torch.from_numpy(
                inp
            ),
            torch.from_numpy(
                target
            )
        )


# ============================================================
# CREATE TRAIN / VALIDATION DATASETS
# ============================================================

train_dataset = TumorGrowthDataset(
    init_imgs=X_img_all,
    targets=Y_all,
    params=X_params_all,
    indices=train_idx,
    y_min=Y_MIN,
    y_max=Y_MAX
)


val_dataset = TumorGrowthDataset(
    init_imgs=X_img_all,
    targets=Y_all,
    params=X_params_all,
    indices=val_idx,
    y_min=Y_MIN,
    y_max=Y_MAX
)


loader_kwargs = dict(
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    pin_memory=(
        DEVICE == "cuda"
    )
)


if NUM_WORKERS > 0:

    loader_kwargs[
        "persistent_workers"
    ] = True


train_loader = DataLoader(
    train_dataset,
    shuffle=True,
    **loader_kwargs
)


val_loader = DataLoader(
    val_dataset,
    shuffle=False,
    **loader_kwargs
)


print("\nDataset sizes:")

print(
    "Train:",
    len(train_dataset)
)

print(
    "Val  :",
    len(val_dataset)
)


# ============================================================
# SANITY CHECK
# ============================================================

sanity_inp, sanity_target = next(
    iter(
        train_loader
    )
)


print("\nSanity-check batch:")

print(
    "Input shape :",
    sanity_inp.shape
)

print(
    "Target shape:",
    sanity_target.shape
)

print(
    "Input range :",
    float(
        sanity_inp.min()
    ),
    float(
        sanity_inp.max()
    )
)

print(
    "Target range:",
    float(
        sanity_target.min()
    ),
    float(
        sanity_target.max()
    )
)


if (
    sanity_inp.shape[1:]
    !=
    (4, 256, 256)
):
    raise ValueError(
        "Incorrect model input shape."
    )


if (
    sanity_target.shape[1:]
    !=
    (1, 256, 256)
):
    raise ValueError(
        "Incorrect target shape."
    )


# ============================================================
# CONVOLUTION BLOCK
# ============================================================

class ConvBlock(nn.Module):

    def __init__(
        self,
        in_ch,
        out_ch
    ):

        super().__init__()


        self.block = nn.Sequential(

            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                out_ch
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Conv2d(
                out_ch,
                out_ch,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                out_ch
            ),

            nn.ReLU(
                inplace=True
            )
        )


    def forward(
        self,
        x
    ):

        return self.block(
            x
        )


# ============================================================
# ATTENTION GATE
# ============================================================

class AttentionGate(nn.Module):

    def __init__(
        self,
        F_g,
        F_l,
        F_int
    ):

        super().__init__()


        self.W_g = nn.Sequential(

            nn.Conv2d(
                F_g,
                F_int,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(
                F_int
            )
        )


        self.W_x = nn.Sequential(

            nn.Conv2d(
                F_l,
                F_int,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(
                F_int
            )
        )


        self.psi = nn.Sequential(

            nn.Conv2d(
                F_int,
                1,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(
                1
            ),

            nn.Sigmoid()
        )


        self.relu = nn.ReLU(
            inplace=True
        )


    def forward(
        self,
        g,
        x
    ):


        if (
            g.shape[2:]
            !=
            x.shape[2:]
        ):

            g = F.interpolate(
                g,
                size=x.shape[2:],
                mode="bilinear",
                align_corners=False
            )


        psi = self.relu(
            self.W_g(g)
            +
            self.W_x(x)
        )


        psi = self.psi(
            psi
        )


        return (
            x * psi
        )


# ============================================================
# ATTENTION U-NET MODEL
# ============================================================

class AttentionUNet(nn.Module):

    def __init__(
        self,
        in_channels=4,
        out_channels=1
    ):

        super().__init__()


        self.pool = nn.MaxPool2d(
            2,
            2
        )


        self.enc1 = ConvBlock(
            in_channels,
            32
        )


        self.enc2 = ConvBlock(
            32,
            64
        )


        self.enc3 = ConvBlock(
            64,
            128
        )


        self.enc4 = ConvBlock(
            128,
            256
        )


        self.bottleneck = ConvBlock(
            256,
            512
        )


        self.up4 = nn.Conv2d(
            512,
            256,
            kernel_size=3,
            padding=1
        )


        self.att4 = AttentionGate(
            256,
            256,
            128
        )


        self.dec4 = ConvBlock(
            512,
            256
        )


        self.up3 = nn.Conv2d(
            256,
            128,
            kernel_size=3,
            padding=1
        )


        self.att3 = AttentionGate(
            128,
            128,
            64
        )


        self.dec3 = ConvBlock(
            256,
            128
        )


        self.up2 = nn.Conv2d(
            128,
            64,
            kernel_size=3,
            padding=1
        )


        self.att2 = AttentionGate(
            64,
            64,
            32
        )


        self.dec2 = ConvBlock(
            128,
            64
        )


        self.up1 = nn.Conv2d(
            64,
            32,
            kernel_size=3,
            padding=1
        )


        self.att1 = AttentionGate(
            32,
            32,
            16
        )


        self.dec1 = ConvBlock(
            64,
            32
        )


        self.out = nn.Conv2d(
            32,
            out_channels,
            kernel_size=1
        )


    def forward(
        self,
        x
    ):


        e1 = self.enc1(
            x
        )


        e2 = self.enc2(
            self.pool(
                e1
            )
        )


        e3 = self.enc3(
            self.pool(
                e2
            )
        )


        e4 = self.enc4(
            self.pool(
                e3
            )
        )


        b = self.bottleneck(
            self.pool(
                e4
            )
        )


        d4 = F.interpolate(
            b,
            size=e4.shape[2:],
            mode="bilinear",
            align_corners=False
        )


        d4 = self.up4(
            d4
        )


        a4 = self.att4(
            d4,
            e4
        )


        d4 = self.dec4(
            torch.cat(
                [
                    a4,
                    d4
                ],
                dim=1
            )
        )


        d3 = F.interpolate(
            d4,
            size=e3.shape[2:],
            mode="bilinear",
            align_corners=False
        )


        d3 = self.up3(
            d3
        )


        a3 = self.att3(
            d3,
            e3
        )


        d3 = self.dec3(
            torch.cat(
                [
                    a3,
                    d3
                ],
                dim=1
            )
        )


        d2 = F.interpolate(
            d3,
            size=e2.shape[2:],
            mode="bilinear",
            align_corners=False
        )


        d2 = self.up2(
            d2
        )


        a2 = self.att2(
            d2,
            e2
        )


        d2 = self.dec2(
            torch.cat(
                [
                    a2,
                    d2
                ],
                dim=1
            )
        )


        d1 = F.interpolate(
            d2,
            size=e1.shape[2:],
            mode="bilinear",
            align_corners=False
        )


        d1 = self.up1(
            d1
        )


        a1 = self.att1(
            d1,
            e1
        )


        d1 = self.dec1(
            torch.cat(
                [
                    a1,
                    d1
                ],
                dim=1
            )
        )


        return torch.sigmoid(
            self.out(
                d1
            )
        )


model = AttentionUNet(
    in_channels=4,
    out_channels=1
).to(
    DEVICE
)


print(
    "\nModel created."
)


# ============================================================
# METRICS
# ============================================================

def compute_metrics(
    pred,
    target,
    threshold=METRIC_THRESHOLD_NORM,
    eps=1e-6
):


    pred_bin = (
        pred > threshold
    ).float()


    target_bin = (
        target > threshold
    ).float()


    pixel_acc = (
        pred_bin
        ==
        target_bin
    ).float().mean().item()


    pred_flat = pred_bin.reshape(
        pred_bin.size(0),
        -1
    )


    target_flat = target_bin.reshape(
        target_bin.size(0),
        -1
    )


    intersection = (
        pred_flat
        *
        target_flat
    ).sum(
        dim=1
    )


    dice_den = (
        pred_flat.sum(
            dim=1
        )
        +
        target_flat.sum(
            dim=1
        )
    )


    dice = (
        (
            2.0
            *
            intersection
            +
            eps
        )
        /
        (
            dice_den
            +
            eps
        )
    ).mean().item()


    union = (
        (
            pred_flat
            +
            target_flat
        )
        >
        0
    ).float().sum(
        dim=1
    )


    iou = (
        (
            intersection
            +
            eps
        )
        /
        (
            union
            +
            eps
        )
    ).mean().item()


    mae_raw = (
        torch.abs(
            pred
            -
            target
        ).mean().item()
        *
        Y_RANGE
    )


    return (
        pixel_acc,
        dice,
        iou,
        mae_raw
    )


# ============================================================
# FALSE POSITIVE PENALTY
# ============================================================

def false_positive_penalty(
    pred,
    target
):

    bg_mask = (
        target
        <=
        LOSS_MASK_THRESHOLD_NORM
    ).float()


    return (
        pred
        *
        bg_mask
    ).mean()


# ============================================================
# SOFT DICE LOSS
# ============================================================

def soft_dice_loss(
    pred,
    target,
    eps=1e-6
):


    pred_flat = pred.reshape(
        pred.size(0),
        -1
    )


    target_flat = target.reshape(
        target.size(0),
        -1
    )


    intersection = (
        pred_flat
        *
        target_flat
    ).sum(
        dim=1
    )


    denom = (
        pred_flat.sum(
            dim=1
        )
        +
        target_flat.sum(
            dim=1
        )
    )


    dice = (
        2.0
        *
        intersection
        +
        eps
    ) / (
        denom
        +
        eps
    )


    return (
        1.0
        -
        dice.mean()
    )


# ============================================================
# WEIGHTED HUBER LOSS
# ============================================================

def spatial_weighted_huber_loss(
    pred,
    target,
    loc_map
):

    # Tumor region mask
    tumor_mask = (
        target
        >
        LOSS_MASK_THRESHOLD_NORM
    ).float()


    # Background weight = 1
    # Tumor weight = 1 + 50 = 51
    weights = (
        1.0
        +
        TUMOR_WEIGHT
        *
        tumor_mask
    )


    # Additional weight around exact
    # supplied tumor-starting pixel
    weights = (
        weights
        *
        (
            1.0
            +
            LOCATION_WEIGHT
            *
            loc_map
        )
    )


    # Pixel-wise Huber / Smooth L1 loss
    huber = F.smooth_l1_loss(
        pred,
        target,
        reduction="none",
        beta=HUBER_BETA
    )


    weighted_huber = (
        huber
        *
        weights
    ).mean()


    return weighted_huber


# ============================================================
# FINAL COMBINED LOSS
# ============================================================

def final_loss(
    pred,
    target,
    loc_map
):


    reg = spatial_weighted_huber_loss(
        pred,
        target,
        loc_map
    )


    dice = soft_dice_loss(
        pred,
        target
    )


    fp = false_positive_penalty(
        pred,
        target
    )


    return (
        0.60
        *
        reg
        +
        0.25
        *
        dice
        +
        0.15
        *
        fp
    )


# ============================================================
# TRAIN / VALIDATION FUNCTION
# ============================================================

def run_epoch(
    model,
    loader,
    optimizer=None
):


    is_train = (
        optimizer
        is not None
    )


    if is_train:
        model.train()
    else:
        model.eval()


    total_loss = 0.0
    total_acc = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_mae_raw = 0.0
    total_count = 0


    with torch.set_grad_enabled(
        is_train
    ):


        for inp, target in loader:


            inp = inp.to(
                DEVICE,
                non_blocking=True
            )


            target = target.to(
                DEVICE,
                non_blocking=True
            )


            pred = model(
                inp
            )


            loc_map = inp[
                :,
                1:2,
                :,
                :
            ]


            loss = final_loss(
                pred,
                target,
                loc_map
            )


            if is_train:


                optimizer.zero_grad(
                    set_to_none=True
                )


                loss.backward()


                optimizer.step()


            bs = inp.size(
                0
            )


            (
                acc,
                dice,
                iou,
                mae_raw
            ) = compute_metrics(
                pred.detach(),
                target
            )


            total_loss += (
                loss.item()
                *
                bs
            )


            total_acc += (
                acc
                *
                bs
            )


            total_dice += (
                dice
                *
                bs
            )


            total_iou += (
                iou
                *
                bs
            )


            total_mae_raw += (
                mae_raw
                *
                bs
            )


            total_count += bs


    return {

        "loss":
        total_loss
        /
        max(
            total_count,
            1
        ),

        "acc":
        total_acc
        /
        max(
            total_count,
            1
        ),

        "dice":
        total_dice
        /
        max(
            total_count,
            1
        ),

        "iou":
        total_iou
        /
        max(
            total_count,
            1
        ),

        "mae_raw":
        total_mae_raw
        /
        max(
            total_count,
            1
        )
    }


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================

scheduler = (
    torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6
    )
)


# ============================================================
# TRAINING HISTORY
# ============================================================

best_val_loss = float(
    "inf"
)

best_epoch = 0

epochs_no_improve = 0


history = {

    "train_loss": [],
    "val_loss": [],

    "train_dice": [],
    "val_dice": [],

    "train_iou": [],
    "val_iou": [],

    "train_acc": [],
    "val_acc": [],

    "train_mae_raw": [],
    "val_mae_raw": [],

    "lr": []
}


# ============================================================
# TRAINING LOOP
# ============================================================

print(
    "\nStarting Weighted-Huber "
    "Attention U-Net training...\n"
)


for epoch in range(
    1,
    NUM_EPOCHS + 1
):


    train_metrics = run_epoch(
        model,
        train_loader,
        optimizer
    )


    val_metrics = run_epoch(
        model,
        val_loader,
        optimizer=None
    )


    scheduler.step(
        val_metrics[
            "loss"
        ]
    )


    current_lr = (
        optimizer
        .param_groups[0]
        ["lr"]
    )


    history[
        "train_loss"
    ].append(
        train_metrics[
            "loss"
        ]
    )


    history[
        "val_loss"
    ].append(
        val_metrics[
            "loss"
        ]
    )


    history[
        "train_dice"
    ].append(
        train_metrics[
            "dice"
        ]
    )


    history[
        "val_dice"
    ].append(
        val_metrics[
            "dice"
        ]
    )


    history[
        "train_iou"
    ].append(
        train_metrics[
            "iou"
        ]
    )


    history[
        "val_iou"
    ].append(
        val_metrics[
            "iou"
        ]
    )


    history[
        "train_acc"
    ].append(
        train_metrics[
            "acc"
        ]
    )


    history[
        "val_acc"
    ].append(
        val_metrics[
            "acc"
        ]
    )


    history[
        "train_mae_raw"
    ].append(
        train_metrics[
            "mae_raw"
        ]
    )


    history[
        "val_mae_raw"
    ].append(
        val_metrics[
            "mae_raw"
        ]
    )


    history[
        "lr"
    ].append(
        current_lr
    )


    print(
        f"Epoch [{epoch:03d}/{NUM_EPOCHS}] | "
        f"LR: {current_lr:.2e} | "
        f"Train Loss: {train_metrics['loss']:.6f} | "
        f"Val Loss: {val_metrics['loss']:.6f} | "
        f"Train Dice: {train_metrics['dice']:.4f} | "
        f"Val Dice: {val_metrics['dice']:.4f} | "
        f"Train IoU: {train_metrics['iou']:.4f} | "
        f"Val IoU: {val_metrics['iou']:.4f} | "
        f"Train MAE(raw): {train_metrics['mae_raw']:.6f} | "
        f"Val MAE(raw): {val_metrics['mae_raw']:.6f}",
        flush=True
    )


    # ========================================================
    # SAVE BEST MODEL BASED ON HUBER VALIDATION LOSS
    # ========================================================

    if (
        val_metrics[
            "loss"
        ]
        <
        best_val_loss
    ):


        best_val_loss = (
            val_metrics[
                "loss"
            ]
        )


        best_epoch = epoch

        epochs_no_improve = 0


        best_model_wts = copy.deepcopy(
            model.state_dict()
        )


        torch.save(
            best_model_wts,
            MODEL_SAVE_PATH
        )


        torch.save(
            {

                "epoch":
                epoch,

                "model_state_dict":
                best_model_wts,

                "optimizer_state_dict":
                optimizer.state_dict(),

                "best_val_loss":
                best_val_loss,

                "val_dice":
                val_metrics[
                    "dice"
                ],

                "val_iou":
                val_metrics[
                    "iou"
                ],

                "val_mae_raw":
                val_metrics[
                    "mae_raw"
                ],

                "loss_type":
                "weighted_huber",

                "huber_beta":
                HUBER_BETA,

                "tumor_weight":
                TUMOR_WEIGHT,

                "location_weight":
                LOCATION_WEIGHT,

                "final_loss_reg_weight":
                0.60,

                "final_loss_dice_weight":
                0.25,

                "final_loss_fp_weight":
                0.15,

                "y_min":
                Y_MIN,

                "y_max":
                Y_MAX,

                "time_min":
                TIME_MIN,

                "time_max":
                TIME_MAX,

                "rho_reference":
                RHO_REFERENCE,

                "location_encoding":
                "single_pixel",

                "raw_metric_threshold":
                RAW_METRIC_THRESHOLD,

                "raw_loss_mask_threshold":
                RAW_LOSS_MASK_THRESHOLD,

                "input_shape":
                (4, H, W),

                "target_shape":
                (1, H, W),

                "train_samples":
                len(train_dataset),

                "val_samples":
                len(val_dataset),

                "train_patients":
                len(train_patients),

                "val_patients":
                len(val_patients)
            },

            CHECKPOINT_SAVE_PATH
        )


        print(
            "  -> Best Huber model saved "
            "based on validation loss",
            flush=True
        )


    else:


        epochs_no_improve += 1


        print(
            f"  -> No improvement for "
            f"{epochs_no_improve} epoch(s); "
            f"training continues",
            flush=True
        )


    # ========================================================
    # SAVE HISTORY AFTER EACH EPOCH
    # ========================================================

    np.save(
        HISTORY_SAVE_PATH,
        history,
        allow_pickle=True
    )


# ============================================================
# SAVE FINAL EPOCH MODEL
# ============================================================

torch.save(
    model.state_dict(),
    FINAL_MODEL_SAVE_PATH
)


torch.save(
    {

        "epoch":
        NUM_EPOCHS,

        "model_state_dict":
        model.state_dict(),

        "optimizer_state_dict":
        optimizer.state_dict(),

        "final_lr":
        optimizer.param_groups[0]["lr"],

        "final_train_loss":
        train_metrics[
            "loss"
        ],

        "final_val_loss":
        val_metrics[
            "loss"
        ],

        "final_train_dice":
        train_metrics[
            "dice"
        ],

        "final_val_dice":
        val_metrics[
            "dice"
        ],

        "final_train_iou":
        train_metrics[
            "iou"
        ],

        "final_val_iou":
        val_metrics[
            "iou"
        ],

        "final_train_mae_raw":
        train_metrics[
            "mae_raw"
        ],

        "final_val_mae_raw":
        val_metrics[
            "mae_raw"
        ],

        "best_epoch":
        best_epoch,

        "best_val_loss":
        best_val_loss,

        "loss_type":
        "weighted_huber",

        "huber_beta":
        HUBER_BETA,

        "tumor_weight":
        TUMOR_WEIGHT,

        "location_weight":
        LOCATION_WEIGHT,

        "y_min":
        Y_MIN,

        "y_max":
        Y_MAX,

        "time_min":
        TIME_MIN,

        "time_max":
        TIME_MAX,

        "rho_reference":
        RHO_REFERENCE,

        "location_encoding":
        "single_pixel",

        "raw_metric_threshold":
        RAW_METRIC_THRESHOLD,

        "raw_loss_mask_threshold":
        RAW_LOSS_MASK_THRESHOLD,

        "input_shape":
        (4, H, W),

        "target_shape":
        (1, H, W),

        "train_samples":
        len(train_dataset),

        "val_samples":
        len(val_dataset),

        "train_patients":
        len(train_patients),

        "val_patients":
        len(val_patients)
    },

    FINAL_CHECKPOINT_SAVE_PATH
)


print(
    "\nFinal epoch Huber model "
    "saved successfully."
)


print(
    "Best Huber validation loss:",
    best_val_loss
)

print(
    "Best Huber epoch:",
    best_epoch
)


# ============================================================
# SAVE FINAL HISTORY
# ============================================================

np.save(
    HISTORY_SAVE_PATH,
    history,
    allow_pickle=True
)


# ============================================================
# LOSS CURVE
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history[
        "train_loss"
    ],
    label="Train Loss"
)

plt.plot(
    history[
        "val_loss"
    ],
    label="Validation Loss"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Loss"
)

plt.title(
    "Weighted Huber Training and Validation Loss"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        SAVE_DIR,
        "loss_curve.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# DICE CURVE
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history[
        "train_dice"
    ],
    label="Train Dice"
)

plt.plot(
    history[
        "val_dice"
    ],
    label="Validation Dice"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Dice"
)

plt.title(
    "Training and Validation Dice"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        SAVE_DIR,
        "dice_curve.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# IOU CURVE
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history[
        "train_iou"
    ],
    label="Train IoU"
)

plt.plot(
    history[
        "val_iou"
    ],
    label="Validation IoU"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "IoU"
)

plt.title(
    "Training and Validation IoU"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        SAVE_DIR,
        "iou_curve.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# MAE CURVE
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history[
        "train_mae_raw"
    ],
    label="Train MAE (raw)"
)

plt.plot(
    history[
        "val_mae_raw"
    ],
    label="Validation MAE (raw)"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "MAE"
)

plt.title(
    "Training and Validation MAE"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        SAVE_DIR,
        "mae_curve.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# LEARNING RATE CURVE
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history[
        "lr"
    ],
    label="Learning Rate"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Learning Rate"
)

plt.title(
    "Learning Rate Schedule"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        SAVE_DIR,
        "learning_rate_curve.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# FINISHED
# ============================================================

print(
    "\n======================================"
)

print(
    "WEIGHTED HUBER TRAINING COMPLETE"
)

print(
    "======================================"
)

print(
    "Total epochs completed:",
    NUM_EPOCHS
)

print(
    "Best epoch:",
    best_epoch
)

print(
    "Best validation loss:",
    best_val_loss
)


print(
    "\nBest weights saved to:"
)

print(
    MODEL_SAVE_PATH
)


print(
    "\nBest checkpoint saved to:"
)

print(
    CHECKPOINT_SAVE_PATH
)


print(
    "\nFinal epoch weights saved to:"
)

print(
    FINAL_MODEL_SAVE_PATH
)


print(
    "\nFinal epoch checkpoint saved to:"
)

print(
    FINAL_CHECKPOINT_SAVE_PATH
)


print(
    "\nHistory saved to:"
)

print(
    HISTORY_SAVE_PATH
)


print(
    "\nY min/max saved to:"
)

print(
    Y_MINMAX_PATH
)


print(
    "\nPlots saved to:"
)

print(
    SAVE_DIR
)