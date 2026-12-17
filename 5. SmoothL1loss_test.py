#!/usr/bin/env python
# coding: utf-8

import os
import csv
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader


# ============================================================
# PATHS
# ============================================================

TRAIN_DIR = (
    "/scratch/lustre/home/soda1451/Vit/"
    "Clean_traindataset"
)

TEST_DIR = (
    "/scratch/lustre/home/soda1451/Vit/Clean_traindataset/"
    "Clean_testdataset"
)

MODEL_DIR = os.path.join(
    TRAIN_DIR,
    "Loss_attention_unet_huber_results_256"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "attention_unet_huber_best_weights.pth"
)

Y_MINMAX_PATH = os.path.join(
    MODEL_DIR,
    "train_y_minmax.npy"
)

TRAIN_PATIENT_PATH = os.path.join(
    TRAIN_DIR,
    "patient_ids_train_cleaned.npy"
)

RESULTS_DIR = os.path.join(
    TEST_DIR,
    "F_test_2_results"
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# ============================================================
# TEST DATASET PATHS
# ============================================================

X_IMG_TEST_PATH = os.path.join(
    TEST_DIR,
    "X_img_test_cleaned.npy"
)

X_PARAMS_TEST_PATH = os.path.join(
    TEST_DIR,
    "X_params_test_cleaned.npy"
)

Y_TEST_PATH = os.path.join(
    TEST_DIR,
    "Y_test_cleaned.npy"
)

CASE_IDS_TEST_PATH = os.path.join(
    TEST_DIR,
    "case_ids_test_cleaned.npy"
)

PATIENT_IDS_TEST_PATH = os.path.join(
    TEST_DIR,
    "patient_ids_test_cleaned.npy"
)


# ============================================================
# SETTINGS
# ============================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

BATCH_SIZE = 32
NUM_WORKERS = 4

EXPECTED_TEST_SAMPLES = 11490

TIME_MIN = 100.0
TIME_MAX = 1000.0

RHO_REFERENCE = 0.025

GROUND_TRUTH_THRESHOLD_RAW = 0.01
PREDICTION_THRESHOLD_RAW = 0.0075
RAW_LOSS_MASK_THRESHOLD = 0.01

HUBER_BETA = 0.02

TUMOR_WEIGHT = 50.0
LOCATION_WEIGHT = 5.0


# ============================================================
# PRINT CONFIGURATION
# ============================================================

print(
    "Using device:",
    DEVICE
)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


print(
    "\nEvaluation configuration:"
)

print(
    "Regression loss : Weighted Huber"
)

print(
    "Huber beta      :",
    HUBER_BETA
)

print(
    "Tumor weight    :",
    TUMOR_WEIGHT
)

print(
    "Location weight :",
    LOCATION_WEIGHT
)

print(
    "Location input  : Single-pixel"
)

print(
    "Loss location   : Single-pixel"
)


# ============================================================
# CHECK REQUIRED FILES
# ============================================================

required_files = [

    X_IMG_TEST_PATH,

    X_PARAMS_TEST_PATH,

    Y_TEST_PATH,

    CASE_IDS_TEST_PATH,

    PATIENT_IDS_TEST_PATH,

    MODEL_PATH,

    Y_MINMAX_PATH
]


for path in required_files:

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Missing required file:\n{path}"
        )


print(
    "\nAll required files found."
)


# ============================================================
# LOAD INDEPENDENT TEST DATASET
# ============================================================

X_img_test = np.load(
    X_IMG_TEST_PATH,
    mmap_mode="r"
)

X_params_test = np.load(
    X_PARAMS_TEST_PATH,
    mmap_mode="r"
)

Y_test = np.load(
    Y_TEST_PATH,
    mmap_mode="r"
)

case_ids_test = np.load(
    CASE_IDS_TEST_PATH,
    mmap_mode="r"
)

patient_ids_test = np.load(
    PATIENT_IDS_TEST_PATH,
    mmap_mode="r"
)


print(
    "\nLoaded TEST dataset:"
)

print(
    "X_img      :",
    X_img_test.shape,
    X_img_test.dtype
)

print(
    "X_params   :",
    X_params_test.shape,
    X_params_test.dtype
)

print(
    "Y          :",
    Y_test.shape,
    Y_test.dtype
)

print(
    "case_ids   :",
    case_ids_test.shape,
    case_ids_test.dtype
)

print(
    "patient_ids:",
    patient_ids_test.shape,
    patient_ids_test.dtype
)


# ============================================================
# VERIFY TEST DATASET
# ============================================================

N = len(
    X_params_test
)


if not (
    len(X_img_test)
    ==
    len(X_params_test)
    ==
    len(Y_test)
    ==
    len(case_ids_test)
    ==
    len(patient_ids_test)
):

    raise ValueError(
        "Test dataset arrays have different sample counts."
    )


if X_img_test.ndim != 3:

    raise ValueError(
        f"Expected X_img shape (N,H,W), "
        f"found {X_img_test.shape}"
    )


if Y_test.ndim != 3:

    raise ValueError(
        f"Expected Y shape (N,H,W), "
        f"found {Y_test.shape}"
    )


if X_img_test.shape != Y_test.shape:

    raise ValueError(
        "X_img_test and Y_test shapes do not match."
    )


if X_img_test.shape[1:] != (256, 256):

    raise ValueError(
        f"Expected image size 256x256, "
        f"found {X_img_test.shape[1:]}"
    )


if (
    X_params_test.ndim != 2
    or
    X_params_test.shape[1] != 4
):

    raise ValueError(
        f"Expected X_params shape (N,4), "
        f"found {X_params_test.shape}"
    )


if N != EXPECTED_TEST_SAMPLES:

    raise ValueError(
        f"Expected {EXPECTED_TEST_SAMPLES} "
        f"test samples, found {N}"
    )


H = X_img_test.shape[1]
W = X_img_test.shape[2]


print(
    "\nDataset verification:"
)

print(
    "Test samples   :",
    N
)

print(
    "Image size     :",
    H,
    W
)

print(
    "Unique cases   :",
    len(
        np.unique(
            case_ids_test
        )
    )
)

print(
    "Unique patients:",
    len(
        np.unique(
            patient_ids_test
        )
    )
)


# ============================================================
# CHECK X_IMG RANGE
# ============================================================

check_indices = np.unique(
    np.linspace(
        0,
        N - 1,
        num=min(
            128,
            N
        ),
        dtype=np.int64
    )
)


x_check = np.asarray(
    X_img_test[
        check_indices
    ],
    dtype=np.float32
)


print(
    "\nX_img sampled range:"
)

print(
    "min:",
    float(
        x_check.min()
    )
)

print(
    "max:",
    float(
        x_check.max()
    )
)


if (
    x_check.min() < -1e-6
    or
    x_check.max() > 1.0 + 1e-6
):

    raise ValueError(
        "Test mammograms are not normalized to [0,1]."
    )


# ============================================================
# TRAIN-TEST PATIENT LEAKAGE CHECK
# ============================================================

if not os.path.exists(
    TRAIN_PATIENT_PATH
):

    raise FileNotFoundError(
        "Training patient ID file is required "
        "for train-test leakage verification."
    )


train_patient_ids = np.load(
    TRAIN_PATIENT_PATH,
    mmap_mode="r"
)


train_patients = set(
    np.unique(
        train_patient_ids
    ).tolist()
)


test_patients = set(
    np.unique(
        patient_ids_test
    ).tolist()
)


patient_overlap = (
    train_patients
    &
    test_patients
)


print(
    "\nTrain-test patient leakage check:"
)

print(
    "Training patients:",
    len(
        train_patients
    )
)

print(
    "Test patients    :",
    len(
        test_patients
    )
)

print(
    "Patient overlap  :",
    len(
        patient_overlap
    )
)


if len(
    patient_overlap
) != 0:

    print(
        "\nOverlapping patients:"
    )

    print(
        sorted(
            patient_overlap
        )[:30]
    )

    raise ValueError(
        "STOP: Train-test patient leakage detected."
    )


print(
    "Train-test patient leakage: NONE"
)


# ============================================================
# LOAD TRAINING Y NORMALIZATION
#
# IMPORTANT:
# DO NOT CALCULATE Y_MIN / Y_MAX FROM TEST DATA
# ============================================================

train_y_minmax = np.load(
    Y_MINMAX_PATH
)


Y_MIN = float(
    train_y_minmax[0]
)

Y_MAX = float(
    train_y_minmax[1]
)


if Y_MAX <= Y_MIN:

    raise ValueError(
        "Invalid training Y normalization range."
    )


Y_RANGE = (
    Y_MAX
    -
    Y_MIN
)


print(
    "\nTraining normalization used for TEST:"
)

print(
    "Y_MIN:",
    Y_MIN
)

print(
    "Y_MAX:",
    Y_MAX
)


# ============================================================
# THRESHOLDS
# ============================================================

GROUND_TRUTH_THRESHOLD_NORM = np.clip(
    (
        GROUND_TRUTH_THRESHOLD_RAW
        -
        Y_MIN
    )
    /
    Y_RANGE,
    0.0,
    1.0
)


PREDICTION_THRESHOLD_NORM = np.clip(
    (
        PREDICTION_THRESHOLD_RAW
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


print(
    "\nThresholds:"
)

print(
    f"Ground-truth threshold: "
    f"raw={GROUND_TRUTH_THRESHOLD_RAW} "
    f"-> normalized="
    f"{GROUND_TRUTH_THRESHOLD_NORM:.8f}"
)

print(
    f"Prediction threshold  : "
    f"raw={PREDICTION_THRESHOLD_RAW} "
    f"-> normalized="
    f"{PREDICTION_THRESHOLD_NORM:.8f}"
)

print(
    f"Loss threshold        : "
    f"raw={RAW_LOSS_MASK_THRESHOLD} "
    f"-> normalized="
    f"{LOSS_MASK_THRESHOLD_NORM:.8f}"
)


# ============================================================
# SINGLE-PIXEL LOCATION MAP
# SAME MAP USED DURING TRAINING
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


# ============================================================
# TIME MAP
# ============================================================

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


# ============================================================
# RHO MAP
# ============================================================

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
# TEST DATASET CLASS
# ============================================================

class TumorGrowthTestDataset(
    Dataset
):

    def __init__(
        self,
        init_imgs,
        targets,
        params,
        y_min,
        y_max
    ):

        self.init_imgs = init_imgs

        self.targets = targets

        self.params = params

        self.y_min = float(
            y_min
        )

        self.y_max = float(
            y_max
        )

        self.y_range = (
            self.y_max
            -
            self.y_min
        )

        self.h = init_imgs.shape[1]

        self.w = init_imgs.shape[2]


        # ----------------------------------------------------
        # UNIQUE PARAMETERS FOR CACHING
        # ----------------------------------------------------

        params_array = np.asarray(
            params,
            dtype=np.float32
        )


        unique_locations = np.unique(
            params_array[
                :,
                :2
            ],
            axis=0
        )


        unique_times = np.unique(
            params_array[
                :,
                3
            ]
        )


        unique_rhos = np.unique(
            params_array[
                :,
                2
            ]
        )


        # ----------------------------------------------------
        # LOCATION MAP CACHE
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # TIME MAP CACHE
        # ----------------------------------------------------

        self.time_cache = {}


        for t in unique_times:

            self.time_cache[
                float(t)
            ] = make_time_map(
                t,
                self.h,
                self.w
            )


        # ----------------------------------------------------
        # RHO MAP CACHE
        # ----------------------------------------------------

        self.rho_cache = {}


        for rho in unique_rhos:

            self.rho_cache[
                float(rho)
            ] = make_rho_map(
                rho,
                self.h,
                self.w
            )


        print(
            "\nTest dataset cache:"
        )

        print(
            "Locations :",
            len(
                self.location_cache
            )
        )

        print(
            "Times     :",
            len(
                self.time_cache
            )
        )

        print(
            "Rho values:",
            len(
                self.rho_cache
            )
        )


    def __len__(
        self
    ):

        return len(
            self.params
        )


    def __getitem__(
        self,
        idx
    ):

        x, y, rho, t = (
            self.params[
                idx
            ]
        )


        # ----------------------------------------------------
        # INITIAL MAMMOGRAM
        # ----------------------------------------------------

        init_img = np.asarray(
            self.init_imgs[
                idx
            ],
            dtype=np.float32
        )


        # ----------------------------------------------------
        # RAW TARGET
        # ----------------------------------------------------

        target_raw = np.asarray(
            self.targets[
                idx
            ],
            dtype=np.float32
        )


        # ----------------------------------------------------
        # NORMALIZE TARGET
        # USING TRAINING Y_MIN / Y_MAX ONLY
        # ----------------------------------------------------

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


        key = (
            float(x),
            float(y)
        )


        # Single-pixel map = model input and loss weighting
        location_map = (
            self.location_cache[
                key
            ]
        )

        loss_location_map = location_map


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


        # ----------------------------------------------------
        # FOUR MODEL INPUT CHANNELS
        # ----------------------------------------------------

        inp = np.stack(
            [
                init_img,
                location_map,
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


        loss_location_map = (
            loss_location_map[
                None,
                :,
                :
            ]
        )


        return (

            torch.from_numpy(
                inp
            ),

            torch.from_numpy(
                target
            ),

            torch.from_numpy(
                loss_location_map
            ),

            int(
                idx
            )
        )


# ============================================================
# CREATE TEST DATASET
# ============================================================

test_dataset = TumorGrowthTestDataset(

    init_imgs=X_img_test,

    targets=Y_test,

    params=X_params_test,

    y_min=Y_MIN,

    y_max=Y_MAX
)


# ============================================================
# CREATE TEST DATALOADER
# ============================================================

loader_kwargs = dict(

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=(
        DEVICE == "cuda"
    )
)


if NUM_WORKERS > 0:

    loader_kwargs[
        "persistent_workers"
    ] = True


test_loader = DataLoader(
    test_dataset,
    **loader_kwargs
)


print(
    "\nTest dataset size:",
    len(
        test_dataset
    )
)


# ============================================================
# SANITY CHECK
# ============================================================

(
    sanity_inp,
    sanity_target,
    sanity_loss_location,
    sanity_idx
) = next(
    iter(
        test_loader
    )
)


print(
    "\nSanity-check batch:"
)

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

print(
    "Single-pixel location channel range:",
    float(
        sanity_inp[
            :,
            1
        ].min()
    ),
    float(
        sanity_inp[
            :,
            1
        ].max()
    )
)

print(
    "Loss location map range:",
    float(
        sanity_loss_location.min()
    ),
    float(
        sanity_loss_location.max()
    )
)


if (
    sanity_inp.shape[1:]
    !=
    (4, 256, 256)
):

    raise ValueError(
        "Incorrect test model input shape."
    )


if (
    sanity_target.shape[1:]
    !=
    (1, 256, 256)
):

    raise ValueError(
        "Incorrect test target shape."
    )


# ============================================================
# ATTENTION U-NET MODEL
# SAME ARCHITECTURE USED DURING TRAINING
# ============================================================

class ConvBlock(
    nn.Module
):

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

class AttentionGate(
    nn.Module
):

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
            self.W_g(
                g
            )
            +
            self.W_x(
                x
            )
        )


        psi = self.psi(
            psi
        )


        return (
            x * psi
        )


# ============================================================
# COMPLETE ATTENTION U-NET
# ============================================================

class AttentionUNet(
    nn.Module
):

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


        # Encoder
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


        # Bottleneck
        self.bottleneck = ConvBlock(
            256,
            512
        )


        # Decoder level 4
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


        # Decoder level 3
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


        # Decoder level 2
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


        # Decoder level 1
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

        # Encoder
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


        # Bottleneck
        b = self.bottleneck(
            self.pool(
                e4
            )
        )


        # ----------------------------------------------------
        # DECODER 4
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # DECODER 3
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # DECODER 2
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # DECODER 1
        # ----------------------------------------------------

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


# ============================================================
# CREATE MODEL
# ============================================================

model = AttentionUNet(
    in_channels=4,
    out_channels=1
).to(
    DEVICE
)


# ============================================================
# LOAD BEST TRAINED SINGLE-PIXEL HUBER WEIGHTS
# ============================================================

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)


model.load_state_dict(
    state_dict,
    strict=True
)


model.eval()


print(
    "\nBest single-pixel Huber model loaded successfully."
)

print(
    "Weights:"
)

print(
    MODEL_PATH
)


# ============================================================
# METRICS
# ============================================================

def compute_metric_vectors(
    pred,
    target,
    pred_threshold=PREDICTION_THRESHOLD_NORM,
    target_threshold=GROUND_TRUTH_THRESHOLD_NORM,
    eps=1e-8
):

    # --------------------------------------------------------
    # CONVERT CONTINUOUS MAPS TO BINARY MASKS
    # --------------------------------------------------------

    pred_bin = (
        pred
        >
        pred_threshold
    ).float()


    target_bin = (
        target
        >
        target_threshold
    ).float()


    # --------------------------------------------------------
    # FLATTEN EACH IMAGE SEPARATELY
    # --------------------------------------------------------

    pred_flat = pred_bin.reshape(
        pred_bin.size(0),
        -1
    )

    target_flat = target_bin.reshape(
        target_bin.size(0),
        -1
    )


    # --------------------------------------------------------
    # TRUE POSITIVE
    # --------------------------------------------------------

    tp = (
        pred_flat
        *
        target_flat
    ).sum(
        dim=1
    )


    # --------------------------------------------------------
    # FALSE POSITIVE
    # --------------------------------------------------------

    fp = (
        pred_flat
        *
        (
            1.0
            -
            target_flat
        )
    ).sum(
        dim=1
    )


    # --------------------------------------------------------
    # FALSE NEGATIVE
    # --------------------------------------------------------

    fn = (
        (
            1.0
            -
            pred_flat
        )
        *
        target_flat
    ).sum(
        dim=1
    )


    # --------------------------------------------------------
    # TRUE NEGATIVE
    # --------------------------------------------------------

    tn = (
        (
            1.0
            -
            pred_flat
        )
        *
        (
            1.0
            -
            target_flat
        )
    ).sum(
        dim=1
    )


    # --------------------------------------------------------
    # PIXEL ACCURACY
    # --------------------------------------------------------

    accuracy = (
        tp
        +
        tn
    ) / (
        tp
        +
        tn
        +
        fp
        +
        fn
    ).clamp_min(
        eps
    )


    # --------------------------------------------------------
    # PRECISION
    # --------------------------------------------------------

    precision = (
        tp
    ) / (
        tp
        +
        fp
    ).clamp_min(
        eps
    )


    # --------------------------------------------------------
    # RECALL / SENSITIVITY
    # --------------------------------------------------------

    recall = (
        tp
    ) / (
        tp
        +
        fn
    ).clamp_min(
        eps
    )


    # --------------------------------------------------------
    # F1 SCORE
    # --------------------------------------------------------

    f1 = (
        2.0
        *
        tp
    ) / (
        2.0
        *
        tp
        +
        fp
        +
        fn
    ).clamp_min(
        eps
    )


    # --------------------------------------------------------
    # DICE
    #
    # For the same binary masks:
    # Dice and F1 are mathematically equivalent.
    # --------------------------------------------------------

    dice = (
        2.0
        *
        tp
    ) / (
        2.0
        *
        tp
        +
        fp
        +
        fn
    ).clamp_min(
        eps
    )


    # --------------------------------------------------------
    # IoU
    # --------------------------------------------------------

    iou = (
        tp
    ) / (
        tp
        +
        fp
        +
        fn
    ).clamp_min(
        eps
    )


    # --------------------------------------------------------
    # RAW MAE FOR EACH SAMPLE
    # --------------------------------------------------------

    mae_raw = (

        torch.abs(
            pred
            -
            target
        )

        .mean(
            dim=(
                1,
                2,
                3
            )
        )

        *
        Y_RANGE
    )


    return {

        "accuracy":
        accuracy,

        "precision":
        precision,

        "recall":
        recall,

        "f1":
        f1,

        "dice":
        dice,

        "iou":
        iou,

        "mae_raw":
        mae_raw
    }


# ============================================================
# FALSE-POSITIVE PENALTY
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


    denominator = (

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

        denominator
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
    loss_location_map
):

    # Tumor pixels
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


    # Additional weighting at exact supplied
    # tumor-starting pixel.
    #
    # IMPORTANT:
    # this uses SINGLE-PIXEL map,
    # same single-pixel location map used by the model input.

    weights = (

        weights

        *

        (
            1.0

            +

            LOCATION_WEIGHT
            *
            loss_location_map
        )
    )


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
    loss_location_map
):

    regression = (
        spatial_weighted_huber_loss(
            pred,
            target,
            loss_location_map
        )
    )


    dice_loss = (
        soft_dice_loss(
            pred,
            target
        )
    )


    fp_loss = (
        false_positive_penalty(
            pred,
            target
        )
    )


    return (

        0.60
        *
        regression

        +

        0.25
        *
        dice_loss

        +

        0.15
        *
        fp_loss
    )


# ============================================================
# TEST EVALUATION
# ============================================================

total_loss = 0.0

total_accuracy = 0.0

total_precision = 0.0

total_recall = 0.0

total_f1 = 0.0

total_dice = 0.0

total_iou = 0.0

total_mae_raw = 0.0

total_count = 0


# Store sample-wise results for CSV
per_sample_results = []


print(
    "\nStarting independent TEST evaluation...\n"
)


with torch.no_grad():

    for batch_idx, (
        inp,
        target,
        loss_location_map,
        sample_indices
    ) in enumerate(
        test_loader,
        start=1
    ):


        inp = inp.to(
            DEVICE,
            non_blocking=True
        )


        target = target.to(
            DEVICE,
            non_blocking=True
        )


        loss_location_map = (
            loss_location_map.to(
                DEVICE,
                non_blocking=True
            )
        )


        # ----------------------------------------------------
        # MODEL PREDICTION
        # ----------------------------------------------------

        pred = model(
            inp
        )


        # ----------------------------------------------------
        # TEST LOSS
        # ----------------------------------------------------

        loss = final_loss(
            pred,
            target,
            loss_location_map
        )


        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        metric_vectors = (
            compute_metric_vectors(
                pred,
                target
            )
        )


        bs = inp.size(
            0
        )


        # ----------------------------------------------------
        # ACCUMULATE LOSS
        # ----------------------------------------------------

        total_loss += (
            loss.item()
            *
            bs
        )


        # ----------------------------------------------------
        # ACCUMULATE METRICS
        # ----------------------------------------------------

        total_accuracy += (
            metric_vectors[
                "accuracy"
            ].sum().item()
        )


        total_precision += (
            metric_vectors[
                "precision"
            ].sum().item()
        )


        total_recall += (
            metric_vectors[
                "recall"
            ].sum().item()
        )


        total_f1 += (
            metric_vectors[
                "f1"
            ].sum().item()
        )


        total_dice += (
            metric_vectors[
                "dice"
            ].sum().item()
        )


        total_iou += (
            metric_vectors[
                "iou"
            ].sum().item()
        )


        total_mae_raw += (
            metric_vectors[
                "mae_raw"
            ].sum().item()
        )


        total_count += bs


        # ----------------------------------------------------
        # STORE PER-SAMPLE RESULTS
        # ----------------------------------------------------

        metrics_cpu = {

            key:
            value.detach().cpu().numpy()

            for key, value
            in metric_vectors.items()
        }


        sample_indices_np = (
            sample_indices
            .cpu()
            .numpy()
        )


        for local_i, dataset_idx in enumerate(
            sample_indices_np
        ):

            dataset_idx = int(
                dataset_idx
            )


            x, y, rho, t = (
                X_params_test[
                    dataset_idx
                ]
            )


            per_sample_results.append(
                {

                    "sample_index":
                    dataset_idx,

                    "case_id":
                    int(
                        case_ids_test[
                            dataset_idx
                        ]
                    ),

                    "patient_id":
                    str(
                        patient_ids_test[
                            dataset_idx
                        ]
                    ),

                    "x":
                    float(x),

                    "y":
                    float(y),

                    "rho":
                    float(rho),

                    "time":
                    float(t),

                    "accuracy":
                    float(
                        metrics_cpu[
                            "accuracy"
                        ][
                            local_i
                        ]
                    ),

                    "precision":
                    float(
                        metrics_cpu[
                            "precision"
                        ][
                            local_i
                        ]
                    ),

                    "recall":
                    float(
                        metrics_cpu[
                            "recall"
                        ][
                            local_i
                        ]
                    ),

                    "f1":
                    float(
                        metrics_cpu[
                            "f1"
                        ][
                            local_i
                        ]
                    ),

                    "dice":
                    float(
                        metrics_cpu[
                            "dice"
                        ][
                            local_i
                        ]
                    ),

                    "iou":
                    float(
                        metrics_cpu[
                            "iou"
                        ][
                            local_i
                        ]
                    ),

                    "mae_raw":
                    float(
                        metrics_cpu[
                            "mae_raw"
                        ][
                            local_i
                        ]
                    )
                }
            )


        if (
            batch_idx % 50 == 0
            or
            total_count == N
        ):

            print(
                f"Processed "
                f"{total_count}/{N} "
                f"test samples"
            )


# ============================================================
# FINAL TEST AVERAGES
# ============================================================

TEST_LOSS = (
    total_loss
    /
    total_count
)


TEST_ACCURACY = (
    total_accuracy
    /
    total_count
)


TEST_PRECISION = (
    total_precision
    /
    total_count
)


TEST_RECALL = (
    total_recall
    /
    total_count
)


TEST_F1 = (
    total_f1
    /
    total_count
)


TEST_DICE = (
    total_dice
    /
    total_count
)


TEST_IOU = (
    total_iou
    /
    total_count
)


TEST_MAE_RAW = (
    total_mae_raw
    /
    total_count
)


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

print(
    "\n=============================================="
)

print(
    "INDEPENDENT TEST RESULTS"
)

print(
    "Single-pixel Location + Weighted Huber"
)

print(
    "=============================================="
)

print(
    f"Test samples   : {total_count}"
)

print(
    f"Test Loss      : {TEST_LOSS:.9f}"
)

print(
    f"Test Accuracy  : {TEST_ACCURACY:.6f}"
)

print(
    f"Test Precision : {TEST_PRECISION:.6f}"
)

print(
    f"Test Recall    : {TEST_RECALL:.6f}"
)

print(
    f"Test F1        : {TEST_F1:.6f}"
)

print(
    f"Test Dice      : {TEST_DICE:.6f}"
)

print(
    f"Test IoU       : {TEST_IOU:.6f}"
)

print(
    f"Test MAE(raw)  : {TEST_MAE_RAW:.9f}"
)

print(
    "=============================================="
)


# ============================================================
# SAVE AGGREGATE RESULTS AS .NPY
# ============================================================

test_results = {

    "test_samples":
    int(
        total_count
    ),

    "test_loss":
    float(
        TEST_LOSS
    ),

    "test_accuracy":
    float(
        TEST_ACCURACY
    ),

    "test_precision":
    float(
        TEST_PRECISION
    ),

    "test_recall":
    float(
        TEST_RECALL
    ),

    "test_f1":
    float(
        TEST_F1
    ),

    "test_dice":
    float(
        TEST_DICE
    ),

    "test_iou":
    float(
        TEST_IOU
    ),

    "test_mae_raw":
    float(
        TEST_MAE_RAW
    ),

    "ground_truth_threshold_raw":
    float(
        GROUND_TRUTH_THRESHOLD_RAW
    ),

    "ground_truth_threshold_normalized":
    float(
        GROUND_TRUTH_THRESHOLD_NORM
    ),

    "prediction_threshold_raw":
    float(
        PREDICTION_THRESHOLD_RAW
    ),

    "prediction_threshold_normalized":
    float(
        PREDICTION_THRESHOLD_NORM
    ),

    "y_min":
    float(
        Y_MIN
    ),

    "y_max":
    float(
        Y_MAX
    ),

    "huber_beta":
    float(
        HUBER_BETA
    ),

    "tumor_weight":
    float(
        TUMOR_WEIGHT
    ),

    "location_weight":
    float(
        LOCATION_WEIGHT
    ),

    "location_input":
    "single_pixel",

    "loss_location":
    "single_pixel",

    "model_weights":
    MODEL_PATH
}


NPY_RESULT_PATH = os.path.join(
    RESULTS_DIR,
    "test_metrics.npy"
)


np.save(
    NPY_RESULT_PATH,
    test_results,
    allow_pickle=True
)


# ============================================================
# SAVE READABLE TEST RESULTS AS .TXT
# ============================================================

TXT_RESULT_PATH = os.path.join(
    RESULTS_DIR,
    "test_results.txt"
)


with open(
    TXT_RESULT_PATH,
    "w"
) as f:

    f.write(
        "INDEPENDENT TEST RESULTS\n"
    )

    f.write(
        "Single-pixel Location + Weighted Huber\n"
    )

    f.write(
        "========================================\n\n"
    )

    f.write(
        f"Test samples   : {total_count}\n"
    )

    f.write(
        f"Test Loss      : {TEST_LOSS:.9f}\n"
    )

    f.write(
        f"Test Accuracy  : {TEST_ACCURACY:.6f}\n"
    )

    f.write(
        f"Test Precision : {TEST_PRECISION:.6f}\n"
    )

    f.write(
        f"Test Recall    : {TEST_RECALL:.6f}\n"
    )

    f.write(
        f"Test F1        : {TEST_F1:.6f}\n"
    )

    f.write(
        f"Test Dice      : {TEST_DICE:.6f}\n"
    )

    f.write(
        f"Test IoU       : {TEST_IOU:.6f}\n"
    )

    f.write(
        f"Test MAE(raw)  : {TEST_MAE_RAW:.9f}\n"
    )

    f.write(
        "\nConfiguration\n"
    )

    f.write(
        "========================================\n"
    )

    f.write(
        f"Y_MIN              : {Y_MIN}\n"
    )

    f.write(
        f"Y_MAX              : {Y_MAX}\n"
    )

    f.write(
        f"Ground-truth threshold raw : {GROUND_TRUTH_THRESHOLD_RAW}\n"
    )

    f.write(
        f"Ground-truth threshold norm: {GROUND_TRUTH_THRESHOLD_NORM}\n"
    )

    f.write(
        f"Prediction threshold raw   : {PREDICTION_THRESHOLD_RAW}\n"
    )

    f.write(
        f"Prediction threshold norm  : {PREDICTION_THRESHOLD_NORM}\n"
    )

    f.write(
        f"Huber beta         : {HUBER_BETA}\n"
    )

    f.write(
        f"Tumor weight       : {TUMOR_WEIGHT}\n"
    )

    f.write(
        f"Location weight    : {LOCATION_WEIGHT}\n"
    )

    f.write(
        "Location input     : Single-pixel\n"
    )

    f.write(
        "Loss location map  : Single-pixel\n"
    )

    f.write(
        f"Model weights      : {MODEL_PATH}\n"
    )


# ============================================================
# SAVE PER-SAMPLE METRICS AS CSV
# ============================================================

CSV_RESULT_PATH = os.path.join(
    RESULTS_DIR,
    "per_sample_metrics.csv"
)


fieldnames = [

    "sample_index",

    "case_id",

    "patient_id",

    "x",

    "y",

    "rho",

    "time",

    "accuracy",

    "precision",

    "recall",

    "f1",

    "dice",

    "iou",

    "mae_raw"
]


with open(
    CSV_RESULT_PATH,
    "w",
    newline=""
) as csvfile:

    writer = csv.DictWriter(
        csvfile,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(
        per_sample_results
    )


# ============================================================
# FINAL SAVE CONFIRMATION
# ============================================================

print(
    "\nResults saved successfully."
)

print(
    "\nResults directory:"
)

print(
    RESULTS_DIR
)

print(
    "\nSaved files:"
)

print(
    "1.",
    NPY_RESULT_PATH
)

print(
    "2.",
    TXT_RESULT_PATH
)

print(
    "3.",
    CSV_RESULT_PATH
)


print(
    "\nTEST EVALUATION COMPLETE."
)