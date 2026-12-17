#!/usr/bin/env python
# coding: utf-8

import os
from copy import copy

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# PATHS
# ============================================================

TRAIN_DIR = (
    "/scratch/lustre/home/soda1451/Vit/"
    "Clean_traindataset"
)

TEST_DIR = os.path.join(
    TRAIN_DIR,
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


# ============================================================
# TEST DATA PATHS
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
# OUTPUT DIRECTORY
# ONLY PNG FILES WILL BE SAVED
# ============================================================

OUTPUT_ROOT = os.path.join(
    TEST_DIR,
    "FusedLayerCAM_casewise_separate_images"
)

os.makedirs(
    OUTPUT_ROOT,
    exist_ok=True
)


# ============================================================
# SETTINGS
# ============================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

TIME_MIN = 100.0
TIME_MAX = 1000.0

RHO_REFERENCE = 0.025


# ============================================================
# FIXED FINAL THRESHOLDS
# ============================================================

GROUND_TRUTH_THRESHOLD_RAW = 0.01

# Selected using validation threshold sweep
PREDICTION_THRESHOLD_RAW = 0.0075


# ============================================================
# LAYERCAM SETTINGS
# ============================================================

# Eight layer CAMs are fused with equal weights.
FUSION_LAYER_NAMES = [
    "enc1", "enc2", "enc3", "enc4",
    "dec4", "dec3", "dec2", "dec1"
]

# Explain the model's predicted tumor region
TARGET_MODE = "predicted_region"



TARGET_CASE_IDS = [15,102]


# ============================================================
# EXPECTED TEMPORAL POINTS
# ============================================================

EXPECTED_TIMES = np.array(
    [
        100,
        190,
        280,
        370,
        460,
        550,
        640,
        730,
        820,
        910,
        1000
    ],
    dtype=np.float32
)


# ============================================================
# VISUALIZATION SETTINGS
# ============================================================

FIG_DPI = 300

# GT and prediction tumor concentration
TUMOR_CMAP = "inferno"

# LayerCAM
CAM_CMAP = "turbo"

# Tumor overlay transparency
TUMOR_ALPHA = 0.90

# LayerCAM overlay transparency
CAM_ALPHA = 0.68

# Hide very weak CAM activation
CAM_DISPLAY_THRESHOLD = 0.10


# ============================================================
# DEVICE INFORMATION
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


print("\nConfiguration:")

print(
    "GT threshold raw   :",
    GROUND_TRUTH_THRESHOLD_RAW
)

print(
    "Pred threshold raw :",
    PREDICTION_THRESHOLD_RAW
)

print(
    "Fused LayerCAM layers:",
    FUSION_LAYER_NAMES
)

print(
    "CAM target mode    :",
    TARGET_MODE
)

print(
    "Target case IDs    :",
    TARGET_CASE_IDS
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
# LOAD TEST DATA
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
        "Test arrays have different numbers of samples."
    )


if X_img_test.shape[1:] != (
    256,
    256
):

    raise ValueError(
        f"Expected 256x256 images, "
        f"found {X_img_test.shape[1:]}"
    )


H = X_img_test.shape[1]
W = X_img_test.shape[2]


print(
    "\nLoaded test dataset:"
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
    case_ids_test.shape
)

print(
    "patient_ids:",
    patient_ids_test.shape
)

print(
    "Test samples:",
    N
)


# ============================================================
# LOAD TRAINING NORMALIZATION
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
        "Invalid training Y normalization."
    )


Y_RANGE = (
    Y_MAX
    -
    Y_MIN
)


GT_THRESHOLD_NORM = float(
    np.clip(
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
)


PRED_THRESHOLD_NORM = float(
    np.clip(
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
)


print(
    "\nTraining normalization:"
)

print(
    "Y_MIN:",
    Y_MIN
)

print(
    "Y_MAX:",
    Y_MAX
)

print(
    "GT threshold normalized:",
    GT_THRESHOLD_NORM
)

print(
    "Pred threshold normalized:",
    PRED_THRESHOLD_NORM
)


# ============================================================
# MODEL ARCHITECTURE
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
            x
            *
            psi
        )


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


# ============================================================
# LOAD MODEL
# ============================================================

model = AttentionUNet(
    in_channels=4,
    out_channels=1
).to(
    DEVICE
)


try:

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

except TypeError:

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )


model.load_state_dict(
    state_dict,
    strict=True
)


model.eval()


print(
    "\nBest single-pixel Huber model loaded."
)


# ============================================================
# MULTI-LAYER LAYERCAM EXTRACTOR: EQUAL-WEIGHT FUSION
# ============================================================

class FusedLayerCAMExtractor:
    def __init__(self, model, layer_names):
        self.layer_names = list(layer_names)
        self.activations = {}
        self.handles = []
        for name in self.layer_names:
            layer = getattr(model, name)
            self.handles.append(
                layer.register_forward_hook(self._make_hook(name))
            )

    def _make_hook(self, name):
        def hook(module, inputs, output):
            self.activations[name] = output
            if output.requires_grad:
                output.retain_grad()
        return hook

    @staticmethod
    def _normalize(cam):
        cmin = cam.amin(dim=(-2, -1), keepdim=True)
        cmax = cam.amax(dim=(-2, -1), keepdim=True)
        return (cam - cmin) / (cmax - cmin + 1e-8)

    def generate(self, output_size):
        layer_cams = []
        for name in self.layer_names:
            if name not in self.activations:
                raise RuntimeError(f"No activations captured for {name}")
            activation = self.activations[name]
            gradient = activation.grad
            if gradient is None:
                raise RuntimeError(f"No gradients captured for {name}")

            # LayerCAM: positive spatial gradients * feature activations.
            cam = F.relu((F.relu(gradient) * activation).sum(dim=1, keepdim=True))
            cam = F.interpolate(
                cam, size=output_size, mode="bilinear", align_corners=False
            )
            cam = self._normalize(cam)
            layer_cams.append(cam)

        # Equal weighting, then normalize the combined CAM to [0, 1].
        fused = torch.stack(layer_cams, dim=0).mean(dim=0)
        fused = self._normalize(fused)
        return fused[0, 0].detach().cpu().numpy().astype(np.float32)

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.activations.clear()


layercam = FusedLayerCAMExtractor(model, FUSION_LAYER_NAMES)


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
        (
            h,
            w
        ),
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
            f"Location ({x},{y}) outside image."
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
        (
            h,
            w
        ),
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
        (
            h,
            w
        ),
        rho_norm,
        dtype=np.float32
    )


# ============================================================
# SAFE NAME
# ============================================================

def safe_name(
    value
):

    return (
        f"{float(value):g}"
        .replace(
            ".",
            "p"
        )
        .replace(
            "-",
            "m"
        )
    )


# ============================================================
# SAMPLE METRICS
# ============================================================

def compute_sample_metrics(
    pred,
    target
):

    pred_bin = (
        pred
        >
        PRED_THRESHOLD_NORM
    ).float()


    target_bin = (
        target
        >
        GT_THRESHOLD_NORM
    ).float()


    pred_flat = pred_bin.reshape(
        -1
    )

    target_flat = target_bin.reshape(
        -1
    )


    tp = (
        pred_flat
        *
        target_flat
    ).sum().item()


    fp = (
        pred_flat
        *
        (
            1.0
            -
            target_flat
        )
    ).sum().item()


    fn = (
        (
            1.0
            -
            pred_flat
        )
        *
        target_flat
    ).sum().item()


    eps = 1e-8


    precision = (
        tp
        /
        max(
            tp + fp,
            eps
        )
    )


    recall = (
        tp
        /
        max(
            tp + fn,
            eps
        )
    )


    dice = (
        2.0
        *
        tp
        /
        max(
            2.0
            *
            tp
            +
            fp
            +
            fn,
            eps
        )
    )


    iou = (
        tp
        /
        max(
            tp
            +
            fp
            +
            fn,
            eps
        )
    )


    return {

        "precision":
        precision,

        "recall":
        recall,

        "dice":
        dice,

        "iou":
        iou
    }


# ============================================================
# FUSED LAYERCAM TARGET SCORE
# ============================================================

def make_cam_target_score(
    pred,
    target
):

    if TARGET_MODE == "predicted_region":

        region_mask = (
            pred.detach()
            >
            PRED_THRESHOLD_NORM
        ).float()


    elif TARGET_MODE == "ground_truth_region":

        region_mask = (
            target.detach()
            >
            GT_THRESHOLD_NORM
        ).float()


    else:

        raise ValueError(
            "TARGET_MODE must be "
            "'predicted_region' or "
            "'ground_truth_region'."
        )


    if region_mask.sum().item() < 1:

        flat_pred = (
            pred.detach()
            .reshape(
                -1
            )
        )


        k = max(
            1,
            int(
                0.01
                *
                flat_pred.numel()
            )
        )


        threshold_value = torch.topk(
            flat_pred,
            k
        ).values[-1]


        region_mask = (
            pred.detach()
            >=
            threshold_value
        ).float()


    score = (
        pred
        *
        region_mask
    ).sum() / (
        region_mask.sum()
        +
        1e-8
    )


    return score


# ============================================================
# FIND COMPLETE TRAJECTORIES
# ============================================================

def find_complete_trajectories(
    case_id
):

    case_mask = (
        np.asarray(
            case_ids_test
        )
        ==
        case_id
    )


    case_indices = np.where(
        case_mask
    )[0]


    if len(
        case_indices
    ) == 0:

        return []


    case_params = np.asarray(
        X_params_test[
            case_indices
        ],
        dtype=np.float32
    )


    trajectory_groups = {}


    for local_i, global_idx in enumerate(
        case_indices
    ):

        x, y, rho, t = (
            case_params[
                local_i
            ]
        )


        key = (
            float(x),
            float(y),
            float(rho)
        )


        trajectory_groups.setdefault(
            key,
            []
        ).append(
            (
                float(t),
                int(global_idx)
            )
        )


    complete = []


    for key, records in trajectory_groups.items():

        times_available = np.array(
            sorted(
                [
                    t
                    for t, idx
                    in records
                ]
            ),
            dtype=np.float32
        )


        if (
            len(times_available)
            ==
            len(EXPECTED_TIMES)
            and
            np.allclose(
                times_available,
                EXPECTED_TIMES
            )
        ):

            records_sorted = sorted(
                records,
                key=lambda item: item[0]
            )


            complete.append(
                (
                    key,
                    records_sorted
                )
            )


    complete = sorted(
        complete,
        key=lambda item: item[0]
    )


    return complete


# ============================================================
# VERIFY SAME MAMMOGRAM
# ============================================================

def get_reference_mammogram(
    indices
):

    reference = np.asarray(
        X_img_test[
            indices[0]
        ],
        dtype=np.float32
    )


    for idx in indices[1:]:

        current = np.asarray(
            X_img_test[
                idx
            ],
            dtype=np.float32
        )


        if not np.array_equal(
            current,
            reference
        ):

            raise RuntimeError(
                "Mammogram changes across this trajectory."
            )


    return reference


# ============================================================
# COLORMAP FUNCTIONS
#
# NOTE:
# NO plt.cm.get_cmap()
# NO mpl.cm.get_cmap()
# ============================================================

def get_tumor_cmap():

    tumor_cmap = copy(
        mpl.colormaps[
            TUMOR_CMAP
        ]
    )


    tumor_cmap.set_bad(
        alpha=0.0
    )


    return tumor_cmap


def get_cam_cmap():

    cam_cmap = copy(
        mpl.colormaps[
            CAM_CMAP
        ]
    )


    cam_cmap.set_bad(
        alpha=0.0
    )


    return cam_cmap


# ============================================================
# SAVE INITIAL IMAGE
# ============================================================

def save_initial_image(
    mammogram,
    case_id,
    patient_id,
    x,
    y,
    rho,
    output_path
):

    fig, ax = plt.subplots(
        figsize=(
            5.2,
            5.2
        )
    )


    ax.imshow(
        mammogram,
        cmap="gray",
        vmin=0.0,
        vmax=1.0
    )


    ax.scatter(
        [x],
        [y],
        marker="x",
        s=65,
        linewidths=1.8
    )


    ax.set_title(
        (
            f"Initial image | Case {case_id}\n"
            f"Patient {patient_id} | "
            f"Seed=({x:g}, {y:g})"
        ),
        fontsize=10,
        pad=5
    )


    ax.axis(
        "off"
    )


    fig.subplots_adjust(
        left=0.005,
        right=0.995,
        bottom=0.005,
        top=0.91
    )


    plt.savefig(
        output_path,
        dpi=FIG_DPI,
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor="white"
    )


    plt.close(
        fig
    )


# ============================================================
# SAVE ONE COMMON TUMOR COLORBAR
# ============================================================

def save_tumor_colorbar(
    shared_vmax,
    output_path
):

    tumor_cmap = get_tumor_cmap()


    fig = plt.figure(
        figsize=(
            1.4,
            4.2
        )
    )


    ax = fig.add_axes(
        [
            0.28,
            0.08,
            0.28,
            0.84
        ]
    )


    norm = mpl.colors.Normalize(
        vmin=0.0,
        vmax=max(
            shared_vmax,
            1e-8
        )
    )


    scalar_map = mpl.cm.ScalarMappable(
        norm=norm,
        cmap=tumor_cmap
    )


    scalar_map.set_array(
        []
    )


    cbar = fig.colorbar(
        scalar_map,
        cax=ax,
        orientation="vertical"
    )


    cbar.set_label(
        "Tumor concentration",
        fontsize=10
    )


    cbar.ax.tick_params(
        labelsize=9
    )


    plt.savefig(
        output_path,
        dpi=FIG_DPI,
        bbox_inches="tight",
        pad_inches=0.03,
        facecolor="white"
    )


    plt.close(
        fig
    )


# ============================================================
# SAVE ONE TIME POINT IMAGE
#
# Ground truth overlay
# Prediction overlay
# LayerCAM overlay
# ============================================================

def save_time_image(
    mammogram,
    target_raw,
    pred_raw,
    cam,
    metrics,
    time_value,
    x,
    y,
    shared_vmax,
    output_path
):

    # --------------------------------------------------------
    # FIXED EVALUATION MASKS
    # --------------------------------------------------------

    gt_mask = (
        target_raw
        >
        GROUND_TRUTH_THRESHOLD_RAW
    )


    pred_mask = (
        pred_raw
        >
        PREDICTION_THRESHOLD_RAW
    )


    # --------------------------------------------------------
    # DISPLAY ONLY POSITIVE TUMOR REGION
    # --------------------------------------------------------

    gt_display = np.ma.masked_where(
        ~gt_mask,
        target_raw
    )


    pred_display = np.ma.masked_where(
        ~pred_mask,
        pred_raw
    )


    tumor_cmap = get_tumor_cmap()


    # --------------------------------------------------------
    # CAM DISPLAY
    # --------------------------------------------------------

    cam_display = np.ma.masked_less(
        cam,
        CAM_DISPLAY_THRESHOLD
    )


    cam_cmap = get_cam_cmap()


    # ========================================================
    # CREATE FIGURE
    # ========================================================

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(
            9.6,
            3.3
        )
    )


    # ========================================================
    # 1. GROUND TRUTH
    # ========================================================

    axes[0].imshow(
        mammogram,
        cmap="gray",
        vmin=0.0,
        vmax=1.0
    )


    axes[0].imshow(
        gt_display,
        cmap=tumor_cmap,
        vmin=0.0,
        vmax=shared_vmax,
        alpha=TUMOR_ALPHA,
        interpolation="bilinear"
    )


    axes[0].set_title(
        "Ground truth",
        fontsize=10.5,
        pad=3
    )


    axes[0].axis(
        "off"
    )


    # ========================================================
    # 2. PREDICTION
    # ========================================================

    axes[1].imshow(
        mammogram,
        cmap="gray",
        vmin=0.0,
        vmax=1.0
    )


    axes[1].imshow(
        pred_display,
        cmap=tumor_cmap,
        vmin=0.0,
        vmax=shared_vmax,
        alpha=TUMOR_ALPHA,
        interpolation="bilinear"
    )


    axes[1].set_title(
        "Prediction",
        fontsize=10.5,
        pad=3
    )


    axes[1].axis(
        "off"
    )


    # ========================================================
    # 3. LAYERCAM
    # ========================================================

    axes[2].imshow(
        mammogram,
        cmap="gray",
        vmin=0.0,
        vmax=1.0
    )


    axes[2].imshow(
        cam_display,
        cmap=cam_cmap,
        vmin=CAM_DISPLAY_THRESHOLD,
        vmax=1.0,
        alpha=CAM_ALPHA,
        interpolation="bilinear"
    )


    # Seed marker only here
    axes[2].scatter(
        [x],
        [y],
        marker="x",
        s=36,
        linewidths=1.4
    )


    axes[2].set_title(
        "Fused LayerCAM",
        fontsize=10.5,
        pad=3
    )


    axes[2].axis(
        "off"
    )


    # ========================================================
    # TITLE WITH METRICS
    # ========================================================

    fig.suptitle(
        (
            f"{int(round(time_value))} days"
            f"   |   "
            f"Dice={metrics['dice']:.3f}"
            f"   |   "
            f"IoU={metrics['iou']:.3f}"
            f"   |   "
            f"Precision={metrics['precision']:.3f}"
            f"   |   "
            f"Recall={metrics['recall']:.3f}"
        ),
        fontsize=10.5,
        y=0.965
    )


    # ========================================================
    # REDUCE WHITE SPACE
    # ========================================================

    fig.subplots_adjust(
        left=0.002,
        right=0.998,
        bottom=0.002,
        top=0.855,
        wspace=0.012
    )


    plt.savefig(
        output_path,
        dpi=FIG_DPI,
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor="white"
    )


    plt.close(
        fig
    )


# ============================================================
# MAIN PROCESSING
# ============================================================

for case_id in TARGET_CASE_IDS:

    print(
        "\n"
        +
        "=" * 70
    )

    print(
        f"PROCESSING CASE {case_id}"
    )

    print(
        "=" * 70
    )


    trajectories = find_complete_trajectories(
        case_id
    )


    if len(
        trajectories
    ) == 0:

        print(
            f"No complete 11-time trajectories "
            f"found for case {case_id}."
        )

        continue


    print(
        "Complete locations found:",
        len(
            trajectories
        )
    )


    # ========================================================
    # CASE DIRECTORY
    # ========================================================

    case_dir = os.path.join(
        OUTPUT_ROOT,
        f"case_{case_id}"
    )


    os.makedirs(
        case_dir,
        exist_ok=True
    )


    # ========================================================
    # PROCESS EACH COMPLETE LOCATION
    # ========================================================

    for location_number, (
        key,
        records
    ) in enumerate(
        trajectories,
        start=1
    ):

        x, y, rho = key


        selected_indices = [
            idx
            for t, idx
            in records
        ]


        patient_ids_selected = np.unique(
            np.asarray(
                patient_ids_test[
                    selected_indices
                ]
            )
        )


        if len(
            patient_ids_selected
        ) != 1:

            print(
                f"Skipping location "
                f"{location_number}: "
                f"multiple patient IDs."
            )

            continue


        patient_id = str(
            patient_ids_selected[0]
        )


        # ====================================================
        # VERIFY SAME MAMMOGRAM
        # ====================================================

        try:

            reference_mammogram = (
                get_reference_mammogram(
                    selected_indices
                )
            )

        except RuntimeError as error:

            print(
                f"Skipping location "
                f"{location_number}: "
                f"{error}"
            )

            continue


        # ====================================================
        # LOCATION DIRECTORY
        # ====================================================

        location_folder_name = (
            f"location_{location_number:03d}_"
            f"x_{safe_name(x)}_"
            f"y_{safe_name(y)}_"
            f"rho_{safe_name(rho)}"
        )


        location_dir = os.path.join(
            case_dir,
            location_folder_name
        )


        os.makedirs(
            location_dir,
            exist_ok=True
        )


        print(
            f"\nLocation "
            f"{location_number}/"
            f"{len(trajectories)}"
        )


        print(
            "Patient:",
            patient_id
        )


        print(
            "x:",
            x,
            "| y:",
            y,
            "| rho:",
            rho
        )


        # ====================================================
        # SAVE INITIAL IMAGE ONCE
        # ====================================================

        initial_image_path = os.path.join(
            location_dir,
            "initial_image.png"
        )


        save_initial_image(

            mammogram=
            reference_mammogram,

            case_id=
            case_id,

            patient_id=
            patient_id,

            x=
            x,

            y=
            y,

            rho=
            rho,

            output_path=
            initial_image_path
        )


        print(
            "Saved:",
            initial_image_path
        )


        # ====================================================
        # PROCESS ALL TIMES
        # ====================================================

        temporal_results = []


        for time_value, idx in records:

            print(
                f"  Processing "
                f"{int(round(time_value))} days"
            )


            mammogram = np.asarray(
                X_img_test[
                    idx
                ],
                dtype=np.float32
            )


            target_raw = np.asarray(
                Y_test[
                    idx
                ],
                dtype=np.float32
            )


            # ------------------------------------------------
            # NORMALIZE TARGET
            # ------------------------------------------------

            target_norm = (
                target_raw
                -
                Y_MIN
            ) / (
                Y_RANGE
                +
                1e-8
            )


            target_norm = np.clip(
                target_norm,
                0.0,
                1.0
            ).astype(
                np.float32
            )


            # ------------------------------------------------
            # CREATE INPUT MAPS
            # ------------------------------------------------

            location_map = make_location_map(
                x,
                y,
                H,
                W
            )


            time_map = make_time_map(
                time_value,
                H,
                W
            )


            rho_map = make_rho_map(
                rho,
                H,
                W
            )


            inp = np.stack(
                [
                    mammogram,
                    location_map,
                    time_map,
                    rho_map
                ],
                axis=0
            ).astype(
                np.float32
            )


            inp_tensor = torch.from_numpy(
                inp[
                    None,
                    ...
                ]
            ).to(
                DEVICE
            )


            target_tensor = torch.from_numpy(
                target_norm[
                    None,
                    None,
                    :,
                    :
                ]
            ).to(
                DEVICE
            )


            # ------------------------------------------------
            # FORWARD PASS
            # ------------------------------------------------

            model.zero_grad(
                set_to_none=True
            )


            pred = model(
                inp_tensor
            )


            # ------------------------------------------------
            # METRICS
            # ------------------------------------------------

            metrics = compute_sample_metrics(
                pred.detach(),
                target_tensor.detach()
            )


            # ------------------------------------------------
            # FUSED LAYERCAM TARGET SCORE
            # ------------------------------------------------

            target_score = make_cam_target_score(
                pred,
                target_tensor
            )


            target_score.backward()


            # ------------------------------------------------
            # GENERATE FUSED LAYERCAM
            # ------------------------------------------------

            cam = layercam.generate(
                output_size=(
                    H,
                    W
                )
            )


            # ------------------------------------------------
            # PREDICTION BACK TO RAW SCALE
            # ------------------------------------------------

            pred_norm = (
                pred.detach()
                .cpu()
                .numpy()[
                    0,
                    0
                ]
            )


            pred_raw = (
                pred_norm
                *
                Y_RANGE
                +
                Y_MIN
            ).astype(
                np.float32
            )


            # ------------------------------------------------
            # DIAGNOSTICS
            # ------------------------------------------------

            gt_positive = int(
                (
                    target_raw
                    >
                    GROUND_TRUTH_THRESHOLD_RAW
                ).sum()
            )


            pred_positive = int(
                (
                    pred_raw
                    >
                    PREDICTION_THRESHOLD_RAW
                ).sum()
            )


            print(
                f"    GT pixels="
                f"{gt_positive}"
                f" | Pred pixels="
                f"{pred_positive}"
                f" | Dice="
                f"{metrics['dice']:.4f}"
                f" | IoU="
                f"{metrics['iou']:.4f}"
            )


            # ------------------------------------------------
            # TEMPORARY STORAGE ONLY
            # ------------------------------------------------

            temporal_results.append(
                {

                    "time":
                    int(
                        round(
                            time_value
                        )
                    ),

                    "target_raw":
                    target_raw,

                    "pred_raw":
                    pred_raw,

                    "cam":
                    cam,

                    "metrics":
                    metrics
                }
            )


        # ====================================================
        # COMMON CONCENTRATION SCALE
        # SAME FOR ALL 11 TIMES OF THIS LOCATION
        # ====================================================

        shared_vmax = max(

            max(
                float(
                    np.max(
                        result[
                            "target_raw"
                        ]
                    )
                )
                for result
                in temporal_results
            ),

            max(
                float(
                    np.max(
                        result[
                            "pred_raw"
                        ]
                    )
                )
                for result
                in temporal_results
            ),

            1e-8
        )


        print(
            "Shared concentration vmax:",
            shared_vmax
        )


        # ====================================================
        # SAVE COMMON COLORBAR ONCE
        # ====================================================

        colorbar_path = os.path.join(
            location_dir,
            "tumor_concentration_scale.png"
        )


        save_tumor_colorbar(

            shared_vmax=
            shared_vmax,

            output_path=
            colorbar_path
        )


        print(
            "Saved:",
            colorbar_path
        )


        # ====================================================
        # SAVE EACH TIME AS SEPARATE PNG
        # ====================================================

        for result in temporal_results:

            t = result[
                "time"
            ]


            output_image_path = os.path.join(
                location_dir,
                f"day_{t:04d}.png"
            )


            save_time_image(

                mammogram=
                reference_mammogram,

                target_raw=
                result[
                    "target_raw"
                ],

                pred_raw=
                result[
                    "pred_raw"
                ],

                cam=
                result[
                    "cam"
                ],

                metrics=
                result[
                    "metrics"
                ],

                time_value=
                t,

                x=
                x,

                y=
                y,

                shared_vmax=
                shared_vmax,

                output_path=
                output_image_path
            )


            print(
                "Saved:",
                output_image_path
            )


        del temporal_results


# ============================================================
# REMOVE FUSED LAYERCAM HOOKS
# ============================================================

layercam.remove()


# ============================================================
# FINISHED
# ============================================================

print(
    "\n"
    +
    "=" * 70
)

print(
    "PROCESSING COMPLETE"
)

print(
    "=" * 70
)

print(
    "Only PNG images were saved."
)

print(
    "\nOutput directory:"
)

print(
    OUTPUT_ROOT
)