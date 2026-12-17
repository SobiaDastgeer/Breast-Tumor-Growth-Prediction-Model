#!/usr/bin/env python
# coding: utf-8

# # Split data patient wise

# In[3]:


import os
import re
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# PATHS
ARCHIVE_DIR = r"D:\VIT model fusion\updated_simu"
CSV_DIR = os.path.join(ARCHIVE_DIR, "csv")
JPEG_DIR = os.path.join(ARCHIVE_DIR, "jpeg")
OUTPUT_ROOT = r"D:\VIT model fusion\updated_simu"

TRAIN_FULL_DIR = os.path.join(OUTPUT_ROOT, "train", "full_images")
TRAIN_CROP_DIR = os.path.join(OUTPUT_ROOT, "train", "cropped_images")
TRAIN_MASK_DIR = os.path.join(OUTPUT_ROOT, "train", "roi_masks")

TEST_FULL_DIR = os.path.join(OUTPUT_ROOT, "test", "full_images")
TEST_CROP_DIR = os.path.join(OUTPUT_ROOT, "test", "cropped_images")
TEST_MASK_DIR = os.path.join(OUTPUT_ROOT, "test", "roi_masks")

for d in [
    TRAIN_FULL_DIR, TRAIN_CROP_DIR, TRAIN_MASK_DIR,
    TEST_FULL_DIR, TEST_CROP_DIR, TEST_MASK_DIR
]:
    os.makedirs(d, exist_ok=True)

# CSV FILES
wanted_csvs = [
    "calc_case_description_train_set.csv",
    "calc_case_description_test_set.csv",
    "mass_case_description_train_set.csv",
    "mass_case_description_test_set.csv",
]

csv_paths = [
    os.path.join(CSV_DIR, f)
    for f in wanted_csvs
    if os.path.exists(os.path.join(CSV_DIR, f))
]

if not csv_paths:
    raise FileNotFoundError("Case-description CSV files not found.")

dicom_info_path = os.path.join(CSV_DIR, "dicom_info.csv")
if not os.path.exists(dicom_info_path):
    raise FileNotFoundError("dicom_info.csv not found.")

dicom_info = pd.read_csv(dicom_info_path)

print("Using CSV files:")
for p in csv_paths:
    print(" -", os.path.basename(p))

print("Using dicom_info.csv")

# LOAD CASE CSVs
dfs = []
for path in csv_paths:
    df = pd.read_csv(path)
    df["source_csv"] = os.path.basename(path)
    dfs.append(df)

data = pd.concat(dfs, ignore_index=True)

# COLUMN NAMES
PATIENT_COL = "patient_id"
SIDE_COL = "left or right breast"
PATHOLOGY_COL = "pathology"
FULL_COL = "image file path"
CROP_COL = "cropped image file path"
MASK_COL = "ROI mask file path"

# HELPERS
def extract_patient_id(text):
    text = str(text)
    match = re.search(r"(P_\d+)", text)
    return match.group(1) if match else None

def normalize_side(text):
    text = str(text).upper().strip()
    if "LEFT" in text:
        return "LEFT"
    if "RIGHT" in text:
        return "RIGHT"
    return None

def clean_text(x):
    if pd.isna(x):
        return ""
    return str(x).strip()

def get_patient_folder(case_path):
    """
    Example:
    Calc-Training_P_00007_LEFT_CC/.../000000.dcm
    returns:
    Calc-Training_P_00007_LEFT_CC
    """
    case_path = clean_text(case_path)
    return case_path.replace("\\", "/").split("/")[0]

def find_image_from_dicom_info(case_path, image_type):
    """
    image_type should be:
    full mammogram images
    cropped images
    ROI mask images
    """
    patient_folder = get_patient_folder(case_path)

    matches = dicom_info[
        (dicom_info["PatientID"].astype(str) == patient_folder) &
        (dicom_info["SeriesDescription"].astype(str) == image_type)
    ]

    if len(matches) == 0:
        return None

    rel_img_path = str(matches.iloc[0]["image_path"]).replace("\\", "/")

    # If image_path starts with CBIS-DDSM/jpeg/, remove it
    rel_img_path = rel_img_path.replace("CBIS-DDSM/jpeg/", "")

    full_path = os.path.join(JPEG_DIR, rel_img_path)

    if os.path.exists(full_path):
        return full_path

    return None

def safe_copy(src, dst_dir, new_name):
    dst = os.path.join(dst_dir, new_name)
    shutil.copy2(src, dst)
    return dst

# FILTER BENIGN + LEFT
data["side_norm"] = data[SIDE_COL].apply(normalize_side)

filtered = data[
    data[PATHOLOGY_COL].astype(str).str.upper().str.contains("BENIGN", na=False) &
    (data["side_norm"] == "LEFT")
].copy()

print(f"\nBenign left rows before cleaning: {len(filtered)}")

# EXTRACT PATIENT ID
filtered["patient_id_extracted"] = filtered[PATIENT_COL].apply(extract_patient_id)

missing_pid = filtered["patient_id_extracted"].isna().sum()
print("Rows with missing patient id:", missing_pid)

filtered = filtered.dropna(subset=["patient_id_extracted"]).copy()

# CLEAN PATH COLUMNS
filtered[FULL_COL] = filtered[FULL_COL].apply(clean_text)
filtered[CROP_COL] = filtered[CROP_COL].apply(clean_text)
filtered[MASK_COL] = filtered[MASK_COL].apply(clean_text)

# REMOVE DUPLICATES
filtered = filtered.drop_duplicates(
    subset=[FULL_COL, CROP_COL, MASK_COL]
).reset_index(drop=True)

print(f"Benign left rows after duplicate removal: {len(filtered)}")
print(f"Unique patients: {filtered['patient_id_extracted'].nunique()}")

# PATIENT-WISE SPLIT
unique_patients = sorted(filtered["patient_id_extracted"].unique())

train_patients, test_patients = train_test_split(
    unique_patients,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

train_df = filtered[filtered["patient_id_extracted"].isin(train_patients)].copy()
test_df = filtered[filtered["patient_id_extracted"].isin(test_patients)].copy()

print("\nPatient-wise split:")
print("Train patients:", len(train_patients))
print("Test patients :", len(test_patients))
print("Train rows    :", len(train_df))
print("Test rows     :", len(test_df))

# SAVE METADATA
filtered.to_csv(os.path.join(OUTPUT_ROOT, "all_benign_left_metadata.csv"), index=False)
train_df.to_csv(os.path.join(OUTPUT_ROOT, "train_metadata.csv"), index=False)
test_df.to_csv(os.path.join(OUTPUT_ROOT, "test_metadata.csv"), index=False)

# COPY FILES
def copy_split(df, split_name, full_dir, crop_dir, mask_dir):
    records = []
    missing = []

    for idx, row in df.iterrows():
        patient_id = row["patient_id_extracted"]

        full_rel = row[FULL_COL]
        crop_rel = row[CROP_COL]
        mask_rel = row[MASK_COL]

        full_src = find_image_from_dicom_info(full_rel, "full mammogram images")
        crop_src = find_image_from_dicom_info(crop_rel, "cropped images")
        mask_src = find_image_from_dicom_info(mask_rel, "ROI mask images")

        row_id = f"{patient_id}_{idx:05d}"

        full_dst_name = None
        crop_dst_name = None
        mask_dst_name = None

        row_missing = []

        if full_src is not None:
            full_ext = os.path.splitext(full_src)[1]
            full_dst_name = f"{row_id}_full{full_ext}"
            safe_copy(full_src, full_dir, full_dst_name)
        else:
            row_missing.append(("full", full_rel))

        if crop_src is not None:
            crop_ext = os.path.splitext(crop_src)[1]
            crop_dst_name = f"{row_id}_crop{crop_ext}"
            safe_copy(crop_src, crop_dir, crop_dst_name)
        else:
            row_missing.append(("crop", crop_rel))

        if mask_src is not None:
            mask_ext = os.path.splitext(mask_src)[1]
            mask_dst_name = f"{row_id}_mask{mask_ext}"
            safe_copy(mask_src, mask_dir, mask_dst_name)
        else:
            row_missing.append(("mask", mask_rel))

        if row_missing:
            missing.append({
                "split": split_name,
                "row_index": idx,
                "patient_id": patient_id,
                "missing_items": row_missing
            })

        records.append({
            "split": split_name,
            "row_index": idx,
            "patient_id": patient_id,
            "full_original": full_rel,
            "crop_original": crop_rel,
            "mask_original": mask_rel,
            "full_source": full_src,
            "crop_source": crop_src,
            "mask_source": mask_src,
            "full_copied_name": full_dst_name,
            "crop_copied_name": crop_dst_name,
            "mask_copied_name": mask_dst_name,
        })

    records_df = pd.DataFrame(records)
    records_df.to_csv(
        os.path.join(OUTPUT_ROOT, f"{split_name}_copied_records.csv"),
        index=False
    )

    if missing:
        with open(os.path.join(OUTPUT_ROOT, f"missing_{split_name}.txt"), "w", encoding="utf-8") as f:
            for item in missing:
                f.write(str(item) + "\n")

    print(f"\n{split_name.upper()} summary:")
    print("Rows processed:", len(df))
    print("Missing rows  :", len(missing))

copy_split(train_df, "train", TRAIN_FULL_DIR, TRAIN_CROP_DIR, TRAIN_MASK_DIR)
copy_split(test_df, "test", TEST_FULL_DIR, TEST_CROP_DIR, TEST_MASK_DIR)

print("\nDone.")
print("Output root:", OUTPUT_ROOT)


# In[1]:


import os

FULL_DIR = r"D:\VIT model fusion\updated_simu\train\full_images"
CROP_DIR = r"D:\VIT model fusion\updated_simu\train\cropped_images"
MASK_DIR = r"D:\VIT model fusion\updated_simu\train\roi_masks"

def get_ids(folder, suffix):
    ids = set()

    for f in os.listdir(folder):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            name = os.path.splitext(f)[0]
            name = name.replace(suffix, "")
            ids.add(name)

    return ids

full_ids = get_ids(FULL_DIR, "_full")
crop_ids = get_ids(CROP_DIR, "_crop")
mask_ids = get_ids(MASK_DIR, "_mask")

common = full_ids & crop_ids & mask_ids

print("Full images :", len(full_ids))
print("Crop images :", len(crop_ids))
print("Masks       :", len(mask_ids))
print("Complete cases (all 3):", len(common))

print("\nCrop but no full:", len(crop_ids - full_ids))
print("Crop but no mask:", len(crop_ids - mask_ids))
print("Full but no mask:", len(full_ids - mask_ids))

print("\nExamples crop but no full:")
print(sorted(crop_ids - full_ids)[:20])

print("\nExamples crop but no mask:")
print(sorted(crop_ids - mask_ids)[:20])


# # Train folder orignal image size dimesnion

# In[4]:


import os
import cv2

TRAIN_FULL_DIR = r"D:\VIT model fusion\updated_simu\train\full_images"
TRAIN_CROP_DIR = r"D:\VIT model fusion\updated_simu\train\cropped_images"
TRAIN_MASK_DIR = r"D:\VIT model fusion\updated_simu\train\roi_masks"

def check_image_sizes(folder, name, max_show=10):
    print(f"\n{name}:")
    files = [f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    print("Total images:", len(files))

    for f in files[:max_show]:
        path = os.path.join(folder, f)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            print(f, "could not read")
            continue

        h, w = img.shape
        print(f"{f}  ->  height={h}, width={w}")

check_image_sizes(TRAIN_FULL_DIR, "Train full images")
check_image_sizes(TRAIN_CROP_DIR, "Train cropped images")
check_image_sizes(TRAIN_MASK_DIR, "Train ROI masks")


# # Test dataset original image size dimensions

# In[5]:


import os
import cv2

TRAIN_FULL_DIR = r"D:\VIT model fusion\updated_simu\test\full_images"
TRAIN_CROP_DIR = r"D:\VIT model fusion\updated_simu\test\cropped_images"
TRAIN_MASK_DIR = r"D:\VIT model fusion\updated_simu\test\roi_masks"

def check_image_sizes(folder, name, max_show=10):
    print(f"\n{name}:")
    files = [f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    print("Total images:", len(files))

    for f in files[:max_show]:
        path = os.path.join(folder, f)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            print(f, "could not read")
            continue

        h, w = img.shape
        print(f"{f}  ->  height={h}, width={w}")

check_image_sizes(TRAIN_FULL_DIR, "Train full images")
check_image_sizes(TRAIN_CROP_DIR, "Train cropped images")
check_image_sizes(TRAIN_MASK_DIR, "Train ROI masks")


# # Original Training dataset image dimensions, mean median and histogram

# In[6]:


import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# PATH TO ORIGINAL IMAGES (BEFORE RESIZING)
# =====================================================
IMAGE_DIR = r"D:\VIT model fusion\updated_simu\train\full_images"

# Supported image formats
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

widths = []
heights = []

# =====================================================
# READ ALL IMAGES
# =====================================================
for root, dirs, files in os.walk(IMAGE_DIR):

    for file in files:

        if file.lower().endswith(IMAGE_EXTENSIONS):

            image_path = os.path.join(root, file)

            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            h, w = img.shape

            heights.append(h)
            widths.append(w)

widths = np.array(widths)
heights = np.array(heights)

# =====================================================
# PRINT STATISTICS
# =====================================================
print("="*60)
print("IMAGE DIMENSION STATISTICS")
print("="*60)

print(f"Number of images : {len(widths)}")

print("\nWIDTH")
print(f"Mean      : {np.mean(widths):.2f}")
print(f"Median    : {np.median(widths):.2f}")
print(f"Std Dev   : {np.std(widths):.2f}")
print(f"Minimum   : {np.min(widths)}")
print(f"Maximum   : {np.max(widths)}")

print("\nHEIGHT")
print(f"Mean      : {np.mean(heights):.2f}")
print(f"Median    : {np.median(heights):.2f}")
print(f"Std Dev   : {np.std(heights):.2f}")
print(f"Minimum   : {np.min(heights)}")
print(f"Maximum   : {np.max(heights)}")

# =====================================================
# HISTOGRAM OF WIDTHS
# =====================================================
plt.figure(figsize=(8,5))
plt.hist(widths, bins=30, edgecolor='black')
plt.xlabel("Image Width (pixels)")
plt.ylabel("Number of Images")
plt.title("Histogram of Original Image Widths")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("width_histogram.png", dpi=300)
plt.show()

# =====================================================
# HISTOGRAM OF HEIGHTS
# =====================================================
plt.figure(figsize=(8,5))
plt.hist(heights, bins=30, edgecolor='black')
plt.xlabel("Image Height (pixels)")
plt.ylabel("Number of Images")
plt.title("Histogram of Original Image Heights")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("height_histogram.png", dpi=300)
plt.show()


# # Original Testing dataset image dimensions, mean median and histogram

# In[7]:


import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# PATH TO ORIGINAL IMAGES (BEFORE RESIZING)
# =====================================================
IMAGE_DIR = r"D:\VIT model fusion\updated_simu\test\full_images"

# Supported image formats
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

widths = []
heights = []

# =====================================================
# READ ALL IMAGES
# =====================================================
for root, dirs, files in os.walk(IMAGE_DIR):

    for file in files:

        if file.lower().endswith(IMAGE_EXTENSIONS):

            image_path = os.path.join(root, file)

            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            h, w = img.shape

            heights.append(h)
            widths.append(w)

widths = np.array(widths)
heights = np.array(heights)

# =====================================================
# PRINT STATISTICS
# =====================================================
print("="*60)
print("IMAGE DIMENSION STATISTICS")
print("="*60)

print(f"Number of images : {len(widths)}")

print("\nWIDTH")
print(f"Mean      : {np.mean(widths):.2f}")
print(f"Median    : {np.median(widths):.2f}")
print(f"Std Dev   : {np.std(widths):.2f}")
print(f"Minimum   : {np.min(widths)}")
print(f"Maximum   : {np.max(widths)}")

print("\nHEIGHT")
print(f"Mean      : {np.mean(heights):.2f}")
print(f"Median    : {np.median(heights):.2f}")
print(f"Std Dev   : {np.std(heights):.2f}")
print(f"Minimum   : {np.min(heights)}")
print(f"Maximum   : {np.max(heights)}")

# =====================================================
# HISTOGRAM OF WIDTHS
# =====================================================
plt.figure(figsize=(8,5))
plt.hist(widths, bins=30, edgecolor='black')
plt.xlabel("Image Width (pixels)")
plt.ylabel("Number of Images")
plt.title("Histogram of Original Image Widths")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("width_histogram.png", dpi=300)
plt.show()

# =====================================================
# HISTOGRAM OF HEIGHTS
# =====================================================
plt.figure(figsize=(8,5))
plt.hist(heights, bins=30, edgecolor='black')
plt.xlabel("Image Height (pixels)")
plt.ylabel("Number of Images")
plt.title("Histogram of Original Image Heights")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("height_histogram.png", dpi=300)
plt.show()


# # Training dataset Breast Image Preprocessing, Mask Generation, and Multi-Resolution Resizing(193, 193), (224, 224), (256, 256)

# In[9]:


import csv
import os
import time

import cv2
import numpy as np

INPUT_DIR = r"D:\VIT model fusion\updated_simu\train\full_images"
CROPPED_IMAGE_OUTPUT_DIR = r"D:\VIT model fusion\updated_simu\train\cropped_images_sim"
CROPPED_MASK_OUTPUT_DIR = r"D:\VIT model fusion\updated_simu\train\cropped_masks_sim"
BASE_OUTPUT_DIR = r"D:\VIT model fusion\updated_simu\train\multi_resolution_outputs"
CSV_OUTPUT_PATH = os.path.join(BASE_OUTPUT_DIR, "preprocessing_resize_information.csv")
TARGET_SIZES = [(193, 193), (224, 224), (256, 256)]
MAX_IMAGES = None
BACKGROUND_THRESHOLD = 10
BORDER_FRACTION = 0.01
VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

os.makedirs(CROPPED_IMAGE_OUTPUT_DIR, exist_ok=True)
os.makedirs(CROPPED_MASK_OUTPUT_DIR, exist_ok=True)
os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

RESOLUTION_FOLDERS = {}
for target_height, target_width in TARGET_SIZES:
    resolution_name = f"{target_height}x{target_width}"
    image_folder = os.path.join(BASE_OUTPUT_DIR, resolution_name, "images")
    mask_folder = os.path.join(BASE_OUTPUT_DIR, resolution_name, "masks")
    os.makedirs(image_folder, exist_ok=True)
    os.makedirs(mask_folder, exist_ok=True)
    RESOLUTION_FOLDERS[(target_height, target_width)] = {
        "images": image_folder,
        "masks": mask_folder,
    }


def convert_to_uint8(image):
    if image.dtype == np.uint8:
        return image
    image = image.astype(np.float32)
    minimum_value = float(np.min(image))
    maximum_value = float(np.max(image))
    if maximum_value <= minimum_value:
        return np.zeros_like(image, dtype=np.uint8)
    normalized = (image - minimum_value) / (maximum_value - minimum_value) * 255.0
    return np.clip(normalized, 0, 255).astype(np.uint8)


def fill_mask_holes(mask):
    flood_filled = mask.copy()
    height, width = mask.shape
    flood_mask = np.zeros((height + 2, width + 2), dtype=np.uint8)
    cv2.floodFill(flood_filled, flood_mask, seedPoint=(0, 0), newVal=255)
    holes = cv2.bitwise_not(flood_filled)
    return cv2.bitwise_or(mask, holes)


def create_ddsm_breast_mask(image, threshold=10, border_fraction=0.01):
    image = convert_to_uint8(image)
    height, width = image.shape
    blurred_image = cv2.GaussianBlur(image, (5, 5), 0)
    binary_mask = np.where(blurred_image > threshold, 255, 0).astype(np.uint8)
    border_width = max(3, int(min(height, width) * border_fraction))
    binary_mask[:border_width, :] = 0
    binary_mask[-border_width:, :] = 0
    binary_mask[:, :border_width] = 0
    binary_mask[:, -border_width:] = 0

    opening_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, opening_kernel, iterations=1)

    number_of_labels, labels, statistics, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    if number_of_labels <= 1:
        return np.zeros_like(image, dtype=np.uint8)

    image_area = height * width
    candidate_labels = []
    for label in range(1, number_of_labels):
        component_area = statistics[label, cv2.CC_STAT_AREA]
        component_width = statistics[label, cv2.CC_STAT_WIDTH]
        component_height = statistics[label, cv2.CC_STAT_HEIGHT]
        sufficiently_large = component_area > 0.10 * image_area
        suitable_dimensions = (
            component_height > 0.40 * height and component_width > 0.25 * width
        )
        if sufficiently_large and suitable_dimensions:
            candidate_labels.append(label)

    if candidate_labels:
        breast_label = max(
            candidate_labels,
            key=lambda current_label: statistics[current_label, cv2.CC_STAT_AREA],
        )
    else:
        breast_label = 1 + np.argmax(statistics[1:, cv2.CC_STAT_AREA])

    breast_mask = np.where(labels == breast_label, 255, 0).astype(np.uint8)
    breast_mask = fill_mask_holes(breast_mask)
    closing_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    breast_mask = cv2.morphologyEx(
        breast_mask, cv2.MORPH_CLOSE, closing_kernel, iterations=1
    )

    nonzero_points = cv2.findNonZero(breast_mask)
    if nonzero_points is not None:
        x_coordinate, y_coordinate, component_width, component_height = cv2.boundingRect(
            nonzero_points
        )
        distance_from_left = x_coordinate
        distance_from_right = width - (x_coordinate + component_width)
        y_start = y_coordinate
        y_end = y_coordinate + component_height
        if distance_from_left <= 2 * border_width:
            breast_mask[y_start:y_end, 0 : x_coordinate + 1] = 255
        if distance_from_right <= 2 * border_width:
            breast_mask[
                y_start:y_end,
                x_coordinate + component_width - 1 : width,
            ] = 255
    return breast_mask


def apply_breast_mask(image, mask):
    return cv2.bitwise_and(image, image, mask=mask)


def ensure_chest_wall_left(image, mask):
    _, width = mask.shape
    strip_width = max(2, int(0.05 * width))
    left_area = np.count_nonzero(mask[:, :strip_width])
    right_area = np.count_nonzero(mask[:, width - strip_width :])
    was_flipped = False
    if right_area > left_area:
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)
        was_flipped = True
    return image, mask, was_flipped


def remove_scanner_frame_after_orientation(image, mask):
    cleaned_image = image.copy()
    cleaned_mask = mask.copy()
    height, width = image.shape
    top_strip = max(3, int(0.025 * height))
    bottom_strip = max(3, int(0.035 * height))
    right_strip = max(3, int(0.025 * width))
    cleaned_image[:top_strip, :] = 0
    cleaned_mask[:top_strip, :] = 0
    cleaned_image[height - bottom_strip :, :] = 0
    cleaned_mask[height - bottom_strip :, :] = 0
    cleaned_image[:, width - right_strip :] = 0
    cleaned_mask[:, width - right_strip :] = 0
    return cleaned_image, cleaned_mask


def remove_left_vertical_scanner_line(
    image,
    mask,
    brightness_threshold=180,
    bright_fraction_threshold=0.60,
    search_fraction=0.12,
):
    cleaned_image = image.copy()
    cleaned_mask = mask.copy()
    _, width = image.shape
    search_width = max(5, int(search_fraction * width))
    bright_pixels = image[:, :search_width] >= brightness_threshold
    column_bright_fraction = np.mean(bright_pixels, axis=0)
    artifact_columns = np.where(
        column_bright_fraction >= bright_fraction_threshold
    )[0]
    if artifact_columns.size > 0:
        first_column = max(0, int(artifact_columns.min()) - 1)
        last_column = min(width, int(artifact_columns.max()) + 2)
        cleaned_image[:, first_column:last_column] = 0
        cleaned_mask[:, first_column:last_column] = 0
    return cleaned_image, cleaned_mask


def crop_to_breast(image, mask, margin_fraction=0.02):
    nonzero_points = cv2.findNonZero(mask)
    if nonzero_points is None:
        raise ValueError("No breast region was found in the mask.")
    x_coordinate, y_coordinate, breast_width, breast_height = cv2.boundingRect(
        nonzero_points
    )
    image_height, image_width = image.shape
    margin = max(2, int(max(breast_width, breast_height) * margin_fraction))
    x_start = max(0, x_coordinate - margin)
    y_start = max(0, y_coordinate - margin)
    x_end = min(image_width, x_coordinate + breast_width + margin)
    y_end = min(image_height, y_coordinate + breast_height + margin)
    cropped_image = image[y_start:y_end, x_start:x_end]
    cropped_mask = mask[y_start:y_end, x_start:x_end]
    return cropped_image, cropped_mask


def calculate_resize_parameters(image_shape, target_size):
    original_height, original_width = image_shape
    target_height, target_width = target_size
    if original_height <= 0 or original_width <= 0:
        raise ValueError("Invalid image dimensions.")
    scale = min(target_width / original_width, target_height / original_height)
    new_width = max(1, int(round(original_width * scale)))
    new_height = max(1, int(round(original_height * scale)))
    new_width = min(new_width, target_width)
    new_height = min(new_height, target_height)
    x_offset = 0
    y_offset = (target_height - new_height) // 2
    return {
        "scale": scale,
        "new_width": new_width,
        "new_height": new_height,
        "x_offset": x_offset,
        "y_offset": y_offset,
    }


def resize_with_zero_padding(image, target_size, resize_parameters, is_mask=False):
    target_height, target_width = target_size
    scale = resize_parameters["scale"]
    new_width = resize_parameters["new_width"]
    new_height = resize_parameters["new_height"]
    x_offset = resize_parameters["x_offset"]
    y_offset = resize_parameters["y_offset"]

    if is_mask:
        interpolation_method = cv2.INTER_NEAREST
    else:
        interpolation_method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR

    resized_image = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation_method,
    )
    output_canvas = np.zeros((target_height, target_width), dtype=image.dtype)
    x_end = x_offset + new_width
    y_end = y_offset + new_height
    output_canvas[y_offset:y_end, x_offset:x_end] = resized_image
    return output_canvas


if not os.path.isdir(INPUT_DIR):
    raise FileNotFoundError(f"Input folder does not exist:\n{INPUT_DIR}")

input_files = sorted(
    filename
    for filename in os.listdir(INPUT_DIR)
    if filename.lower().endswith(VALID_EXTENSIONS)
)
if MAX_IMAGES is not None:
    input_files = input_files[:MAX_IMAGES]

print("Images selected:", len(input_files))

saved_count = 0
skipped_count = 0
csv_rows = []

for file_index, filename in enumerate(input_files, start=1):
    processing_start_time = time.perf_counter()
    input_path = os.path.join(INPUT_DIR, filename)
    original_image = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)

    if original_image is None:
        print("Skipped unreadable image:", filename)
        skipped_count += 1
        continue

    if original_image.ndim == 3:
        original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    original_image = convert_to_uint8(original_image)
    original_full_height, original_full_width = original_image.shape

    try:
        breast_mask = create_ddsm_breast_mask(
            original_image,
            threshold=BACKGROUND_THRESHOLD,
            border_fraction=BORDER_FRACTION,
        )
        if np.count_nonzero(breast_mask) == 0:
            print("No breast detected:", filename)
            skipped_count += 1
            continue

        cleaned_image = apply_breast_mask(original_image, breast_mask)
        cleaned_image, breast_mask, was_flipped = ensure_chest_wall_left(
            cleaned_image, breast_mask
        )
        cleaned_image, breast_mask = remove_scanner_frame_after_orientation(
            cleaned_image, breast_mask
        )
        cleaned_image, breast_mask = remove_left_vertical_scanner_line(
            cleaned_image,
            breast_mask,
            brightness_threshold=180,
            bright_fraction_threshold=0.60,
            search_fraction=0.12,
        )
        cleaned_image = cv2.bitwise_and(
            cleaned_image, cleaned_image, mask=breast_mask
        )

        cropped_image, cropped_mask = crop_to_breast(
            cleaned_image, breast_mask, margin_fraction=0.02
        )
        cropped_mask = np.where(cropped_mask > 0, 255, 0).astype(np.uint8)
        cropped_image[cropped_mask == 0] = 0
        cropped_height, cropped_width = cropped_image.shape
        cropped_aspect_ratio = cropped_width / cropped_height

        file_stem = os.path.splitext(filename)[0]
        output_filename = f"{file_stem}.png"
        cropped_image_path = os.path.join(
            CROPPED_IMAGE_OUTPUT_DIR, output_filename
        )
        cropped_mask_path = os.path.join(CROPPED_MASK_OUTPUT_DIR, output_filename)

        if not cv2.imwrite(cropped_image_path, cropped_image):
            raise IOError("Failed to save cropped image.")
        if not cv2.imwrite(cropped_mask_path, cropped_mask):
            raise IOError("Failed to save cropped mask.")

        resize_information = {}
        for target_size in TARGET_SIZES:
            resize_parameters = calculate_resize_parameters(
                cropped_image.shape, target_size
            )
            resized_image = resize_with_zero_padding(
                cropped_image,
                target_size=target_size,
                resize_parameters=resize_parameters,
                is_mask=False,
            )
            resized_mask = resize_with_zero_padding(
                cropped_mask,
                target_size=target_size,
                resize_parameters=resize_parameters,
                is_mask=True,
            )
            resized_mask = np.where(resized_mask > 0, 255, 0).astype(np.uint8)
            resized_image[resized_mask == 0] = 0

            image_path = os.path.join(
                RESOLUTION_FOLDERS[target_size]["images"], output_filename
            )
            mask_path = os.path.join(
                RESOLUTION_FOLDERS[target_size]["masks"], output_filename
            )

            if not cv2.imwrite(image_path, resized_image):
                raise IOError(f"Failed to save image for {target_size}.")
            if not cv2.imwrite(mask_path, resized_mask):
                raise IOError(f"Failed to save mask for {target_size}.")

            resize_information[target_size] = resize_parameters

        saved_count += 1
        processing_time = time.perf_counter() - processing_start_time

        row = {
            "original_filename": filename,
            "output_filename": output_filename,
            "original_width": original_full_width,
            "original_height": original_full_height,
            "cropped_width": cropped_width,
            "cropped_height": cropped_height,
            "cropped_aspect_ratio": cropped_aspect_ratio,
            "horizontally_flipped": was_flipped,
            "cropped_breast_pixels": int(np.count_nonzero(cropped_mask)),
            "processing_time_seconds": processing_time,
        }

        for target_size in TARGET_SIZES:
            target_height, target_width = target_size
            key = f"{target_height}x{target_width}"
            params = resize_information[target_size]
            row[f"{key}_scale"] = params["scale"]
            row[f"{key}_breast_width"] = params["new_width"]
            row[f"{key}_breast_height"] = params["new_height"]
            row[f"{key}_x_offset"] = params["x_offset"]
            row[f"{key}_y_offset"] = params["y_offset"]

        csv_rows.append(row)

        if saved_count <= 5:
            print(f"\nProcessed: {filename}")
            print("Horizontally flipped:", was_flipped)
            print("Original dimensions:", (original_full_width, original_full_height))
            print("Cropped dimensions:", (cropped_width, cropped_height))
            print("Cropped aspect ratio:", f"{cropped_aspect_ratio:.4f}")
            for target_size in TARGET_SIZES:
                params = resize_information[target_size]
                print(
                    f"{target_size[0]}x{target_size[1]} breast dimensions:",
                    (params["new_width"], params["new_height"]),
                )

        if file_index % 100 == 0 or file_index == len(input_files):
            print(f"Processed {file_index}/{len(input_files)} images...")

    except Exception as error:
        print(f"Skipped {filename}: {error}")
        skipped_count += 1

if csv_rows:
    fieldnames = list(csv_rows[0].keys())
    with open(CSV_OUTPUT_PATH, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    print("\nCSV report saved:", CSV_OUTPUT_PATH)
else:
    print("\nNo CSV report was created because no images were saved.")

print("\nProcessing completed.")
print("Images saved:", saved_count)
print("Images skipped:", skipped_count)
print("Cropped images:", CROPPED_IMAGE_OUTPUT_DIR)
print("Cropped masks:", CROPPED_MASK_OUTPUT_DIR)
for target_size in TARGET_SIZES:
    print(
        f"{target_size[0]}x{target_size[1]} images:",
        RESOLUTION_FOLDERS[target_size]["images"],
    )
    print(
        f"{target_size[0]}x{target_size[1]} masks:",
        RESOLUTION_FOLDERS[target_size]["masks"],
    )


# # Croped Training resolution image (192x192) as as above we find other three resolution
# 

# In[1]:


import os
import cv2
import numpy as np



CROPPED_IMAGE_DIR = (
    r"D:\VIT model fusion\updated_simu\train\cropped_images_sim"
)

CROPPED_MASK_DIR = (
    r"D:\VIT model fusion\updated_simu\train\cropped_masks_sim"
)

OUTPUT_ROOT = (
    r"D:\VIT model fusion\updated_simu\train"
    r"\multi_resolution_outputs\192x192"
)

OUTPUT_IMAGE_DIR = os.path.join(
    OUTPUT_ROOT,
    "images"
)

OUTPUT_MASK_DIR = os.path.join(
    OUTPUT_ROOT,
    "masks"
)

os.makedirs(
    OUTPUT_IMAGE_DIR,
    exist_ok=True
)

os.makedirs(
    OUTPUT_MASK_DIR,
    exist_ok=True
)


# ============================================================
# SETTINGS
# ============================================================

TARGET_SIZE = (192, 192)

VALID_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
)


# ============================================================
# CALCULATE RESIZE PARAMETERS
# ============================================================

def calculate_resize_parameters(image_shape, target_size):

    original_height, original_width = image_shape

    target_height, target_width = target_size

    # Same scale factor for height and width
    # This preserves the aspect ratio
    scale = min(
        target_width / original_width,
        target_height / original_height
    )

    new_width = max(
        1,
        int(round(original_width * scale))
    )

    new_height = max(
        1,
        int(round(original_height * scale))
    )

    new_width = min(
        new_width,
        target_width
    )

    new_height = min(
        new_height,
        target_height
    )

    # Breast remains aligned to the left
    x_offset = 0

    # Zero padding is distributed vertically
    y_offset = (
        target_height - new_height
    ) // 2

    return {
        "scale": scale,
        "new_width": new_width,
        "new_height": new_height,
        "x_offset": x_offset,
        "y_offset": y_offset
    }



def resize_with_zero_padding(
    image,
    target_size,
    resize_parameters,
    is_mask=False
):

    target_height, target_width = target_size

    scale = resize_parameters["scale"]

    new_width = resize_parameters["new_width"]
    new_height = resize_parameters["new_height"]

    x_offset = resize_parameters["x_offset"]
    y_offset = resize_parameters["y_offset"]


    if is_mask:

        interpolation_method = cv2.INTER_NEAREST

    else:

        # Image interpolation
        interpolation_method = (
            cv2.INTER_AREA
            if scale < 1
            else cv2.INTER_LINEAR
        )

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation_method
    )

    # Create black 192x192 canvas
    output = np.zeros(
        (target_height, target_width),
        dtype=image.dtype
    )

    x_end = x_offset + new_width
    y_end = y_offset + new_height

    output[
        y_offset:y_end,
        x_offset:x_end
    ] = resized

    return output



image_files = sorted([
    filename
    for filename in os.listdir(CROPPED_IMAGE_DIR)
    if filename.lower().endswith(VALID_EXTENSIONS)
])

print(
    "Cropped images found:",
    len(image_files)
)




saved_count = 0
missing_masks = 0


for filename in image_files:

    image_path = os.path.join(
        CROPPED_IMAGE_DIR,
        filename
    )

    mask_path = os.path.join(
        CROPPED_MASK_DIR,
        filename
    )



    if not os.path.exists(mask_path):

        print(
            "Mask not found:",
            filename
        )

        missing_masks += 1

        continue




    image = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )




    mask = cv2.imread(
        mask_path,
        cv2.IMREAD_GRAYSCALE
    )


    if image is None or mask is None:

        print(
            "Could not read:",
            filename
        )

        continue




    if image.shape != mask.shape:

        print(
            "Image-mask shape mismatch:",
            filename,
            image.shape,
            mask.shape
        )

        continue




    resize_parameters = (
        calculate_resize_parameters(
            image.shape,
            TARGET_SIZE
        )
    )




    image_192 = resize_with_zero_padding(
        image,
        TARGET_SIZE,
        resize_parameters,
        is_mask=False
    )




    mask_192 = resize_with_zero_padding(
        mask,
        TARGET_SIZE,
        resize_parameters,
        is_mask=True
    )




    mask_192 = np.where(
        mask_192 > 0,
        255,
        0
    ).astype(np.uint8)




    image_192[
        mask_192 == 0
    ] = 0




    output_image_path = os.path.join(
        OUTPUT_IMAGE_DIR,
        filename
    )

    cv2.imwrite(
        output_image_path,
        image_192
    )




    output_mask_path = os.path.join(
        OUTPUT_MASK_DIR,
        filename
    )

    cv2.imwrite(
        output_mask_path,
        mask_192
    )


    saved_count += 1



print("\n===================================")

print("192x192 RESIZING COMPLETED")

print("===================================")

print(
    "Total pairs saved:",
    saved_count
)

print(
    "Missing masks:",
    missing_masks
)

print(
    "\n192x192 images:"
)

print(
    OUTPUT_IMAGE_DIR
)

print(
    "\n192x192 masks:"
)

print(
    OUTPUT_MASK_DIR
)


# # Cropped train images dimesion and Histogram 

# In[12]:


import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# PATH TO ORIGINAL IMAGES (BEFORE RESIZING)
# =====================================================
IMAGE_DIR = r"D:\VIT model fusion\updated_simu\train\cropped_images_sim"
SAVE_DIR = r"D:\VIT model fusion\updated_simu\train\dimension_histograms"

os.makedirs(SAVE_DIR, exist_ok=True)
# Supported image formats
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

widths = []
heights = []

# =====================================================
# READ ALL IMAGES
# =====================================================
for root, dirs, files in os.walk(IMAGE_DIR):

    for file in files:

        if file.lower().endswith(IMAGE_EXTENSIONS):

            image_path = os.path.join(root, file)

            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            h, w = img.shape

            heights.append(h)
            widths.append(w)

widths = np.array(widths)
heights = np.array(heights)

# =====================================================
# PRINT STATISTICS
# =====================================================
print("="*60)
print("IMAGE DIMENSION STATISTICS")
print("="*60)

print(f"Number of images : {len(widths)}")

print("\nWIDTH")
print(f"Mean      : {np.mean(widths):.2f}")
print(f"Median    : {np.median(widths):.2f}")
print(f"Std Dev   : {np.std(widths):.2f}")
print(f"Minimum   : {np.min(widths)}")
print(f"Maximum   : {np.max(widths)}")

print("\nHEIGHT")
print(f"Mean      : {np.mean(heights):.2f}")
print(f"Median    : {np.median(heights):.2f}")
print(f"Std Dev   : {np.std(heights):.2f}")
print(f"Minimum   : {np.min(heights)}")
print(f"Maximum   : {np.max(heights)}")

# =====================================================
# HISTOGRAM OF WIDTHS
# =====================================================
plt.figure(figsize=(8,5))
plt.hist(widths, bins=30, edgecolor='black')
plt.xlabel("Image Width (pixels)")
plt.ylabel("Number of Images")
plt.title("Histogram of cropped Image Widths")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("width_histogram.png", dpi=300)
plt.show()

# =====================================================
# HISTOGRAM OF HEIGHTS
# =====================================================
plt.figure(figsize=(8,5))
plt.hist(heights, bins=30, edgecolor='black')
plt.xlabel("Image Height (pixels)")
plt.ylabel("Number of Images")
plt.title("Histogram of crooped Image Heights")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("height_histogram_croopedimages.png", dpi=300)
plt.show()


# # Testing dataset Breast Image Preprocessing, Mask Generation, and Multi-Resolution Resizing(193, 193), (224, 224), (256, 256)

# In[10]:


import csv
import os
import time

import cv2
import numpy as np

INPUT_DIR = r"D:\VIT model fusion\updated_simu\test\full_images"
CROPPED_IMAGE_OUTPUT_DIR = r"D:\VIT model fusion\updated_simu\test\cropped_images_sim"
CROPPED_MASK_OUTPUT_DIR = r"D:\VIT model fusion\updated_simu\test\cropped_masks_sim"
BASE_OUTPUT_DIR = r"D:\VIT model fusion\updated_simu\test\multi_resolution_outputs"
CSV_OUTPUT_PATH = os.path.join(BASE_OUTPUT_DIR, "test_preprocessing_resize_information.csv")
TARGET_SIZES = [(193, 193), (224, 224), (256, 256)]
MAX_IMAGES = None
BACKGROUND_THRESHOLD = 10
BORDER_FRACTION = 0.01
VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

os.makedirs(CROPPED_IMAGE_OUTPUT_DIR, exist_ok=True)
os.makedirs(CROPPED_MASK_OUTPUT_DIR, exist_ok=True)
os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

RESOLUTION_FOLDERS = {}
for target_height, target_width in TARGET_SIZES:
    resolution_name = f"{target_height}x{target_width}"
    image_folder = os.path.join(BASE_OUTPUT_DIR, resolution_name, "images")
    mask_folder = os.path.join(BASE_OUTPUT_DIR, resolution_name, "masks")
    os.makedirs(image_folder, exist_ok=True)
    os.makedirs(mask_folder, exist_ok=True)
    RESOLUTION_FOLDERS[(target_height, target_width)] = {
        "images": image_folder,
        "masks": mask_folder,
    }


def convert_to_uint8(image):
    if image.dtype == np.uint8:
        return image
    image = image.astype(np.float32)
    minimum_value = float(np.min(image))
    maximum_value = float(np.max(image))
    if maximum_value <= minimum_value:
        return np.zeros_like(image, dtype=np.uint8)
    normalized = (image - minimum_value) / (maximum_value - minimum_value) * 255.0
    return np.clip(normalized, 0, 255).astype(np.uint8)


def fill_mask_holes(mask):
    flood_filled = mask.copy()
    height, width = mask.shape
    flood_mask = np.zeros((height + 2, width + 2), dtype=np.uint8)
    cv2.floodFill(flood_filled, flood_mask, seedPoint=(0, 0), newVal=255)
    holes = cv2.bitwise_not(flood_filled)
    return cv2.bitwise_or(mask, holes)


def create_ddsm_breast_mask(image, threshold=10, border_fraction=0.01):
    image = convert_to_uint8(image)
    height, width = image.shape
    blurred_image = cv2.GaussianBlur(image, (5, 5), 0)
    binary_mask = np.where(blurred_image > threshold, 255, 0).astype(np.uint8)
    border_width = max(3, int(min(height, width) * border_fraction))
    binary_mask[:border_width, :] = 0
    binary_mask[-border_width:, :] = 0
    binary_mask[:, :border_width] = 0
    binary_mask[:, -border_width:] = 0

    opening_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, opening_kernel, iterations=1)

    number_of_labels, labels, statistics, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    if number_of_labels <= 1:
        return np.zeros_like(image, dtype=np.uint8)

    image_area = height * width
    candidate_labels = []
    for label in range(1, number_of_labels):
        component_area = statistics[label, cv2.CC_STAT_AREA]
        component_width = statistics[label, cv2.CC_STAT_WIDTH]
        component_height = statistics[label, cv2.CC_STAT_HEIGHT]
        sufficiently_large = component_area > 0.10 * image_area
        suitable_dimensions = (
            component_height > 0.40 * height and component_width > 0.25 * width
        )
        if sufficiently_large and suitable_dimensions:
            candidate_labels.append(label)

    if candidate_labels:
        breast_label = max(
            candidate_labels,
            key=lambda current_label: statistics[current_label, cv2.CC_STAT_AREA],
        )
    else:
        breast_label = 1 + np.argmax(statistics[1:, cv2.CC_STAT_AREA])

    breast_mask = np.where(labels == breast_label, 255, 0).astype(np.uint8)
    breast_mask = fill_mask_holes(breast_mask)
    closing_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    breast_mask = cv2.morphologyEx(
        breast_mask, cv2.MORPH_CLOSE, closing_kernel, iterations=1
    )

    nonzero_points = cv2.findNonZero(breast_mask)
    if nonzero_points is not None:
        x_coordinate, y_coordinate, component_width, component_height = cv2.boundingRect(
            nonzero_points
        )
        distance_from_left = x_coordinate
        distance_from_right = width - (x_coordinate + component_width)
        y_start = y_coordinate
        y_end = y_coordinate + component_height
        if distance_from_left <= 2 * border_width:
            breast_mask[y_start:y_end, 0 : x_coordinate + 1] = 255
        if distance_from_right <= 2 * border_width:
            breast_mask[
                y_start:y_end,
                x_coordinate + component_width - 1 : width,
            ] = 255
    return breast_mask


def apply_breast_mask(image, mask):
    return cv2.bitwise_and(image, image, mask=mask)


def ensure_chest_wall_left(image, mask):
    _, width = mask.shape
    strip_width = max(2, int(0.05 * width))
    left_area = np.count_nonzero(mask[:, :strip_width])
    right_area = np.count_nonzero(mask[:, width - strip_width :])
    was_flipped = False
    if right_area > left_area:
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)
        was_flipped = True
    return image, mask, was_flipped


def remove_scanner_frame_after_orientation(image, mask):
    cleaned_image = image.copy()
    cleaned_mask = mask.copy()
    height, width = image.shape
    top_strip = max(3, int(0.025 * height))
    bottom_strip = max(3, int(0.035 * height))
    right_strip = max(3, int(0.025 * width))
    cleaned_image[:top_strip, :] = 0
    cleaned_mask[:top_strip, :] = 0
    cleaned_image[height - bottom_strip :, :] = 0
    cleaned_mask[height - bottom_strip :, :] = 0
    cleaned_image[:, width - right_strip :] = 0
    cleaned_mask[:, width - right_strip :] = 0
    return cleaned_image, cleaned_mask


def remove_left_vertical_scanner_line(
    image,
    mask,
    brightness_threshold=180,
    bright_fraction_threshold=0.60,
    search_fraction=0.12,
):
    cleaned_image = image.copy()
    cleaned_mask = mask.copy()
    _, width = image.shape
    search_width = max(5, int(search_fraction * width))
    bright_pixels = image[:, :search_width] >= brightness_threshold
    column_bright_fraction = np.mean(bright_pixels, axis=0)
    artifact_columns = np.where(
        column_bright_fraction >= bright_fraction_threshold
    )[0]
    if artifact_columns.size > 0:
        first_column = max(0, int(artifact_columns.min()) - 1)
        last_column = min(width, int(artifact_columns.max()) + 2)
        cleaned_image[:, first_column:last_column] = 0
        cleaned_mask[:, first_column:last_column] = 0
    return cleaned_image, cleaned_mask


def crop_to_breast(image, mask, margin_fraction=0.02):
    nonzero_points = cv2.findNonZero(mask)
    if nonzero_points is None:
        raise ValueError("No breast region was found in the mask.")
    x_coordinate, y_coordinate, breast_width, breast_height = cv2.boundingRect(
        nonzero_points
    )
    image_height, image_width = image.shape
    margin = max(2, int(max(breast_width, breast_height) * margin_fraction))
    x_start = max(0, x_coordinate - margin)
    y_start = max(0, y_coordinate - margin)
    x_end = min(image_width, x_coordinate + breast_width + margin)
    y_end = min(image_height, y_coordinate + breast_height + margin)
    cropped_image = image[y_start:y_end, x_start:x_end]
    cropped_mask = mask[y_start:y_end, x_start:x_end]
    return cropped_image, cropped_mask


def calculate_resize_parameters(image_shape, target_size):
    original_height, original_width = image_shape
    target_height, target_width = target_size
    if original_height <= 0 or original_width <= 0:
        raise ValueError("Invalid image dimensions.")
    scale = min(target_width / original_width, target_height / original_height)
    new_width = max(1, int(round(original_width * scale)))
    new_height = max(1, int(round(original_height * scale)))
    new_width = min(new_width, target_width)
    new_height = min(new_height, target_height)
    x_offset = 0
    y_offset = (target_height - new_height) // 2
    return {
        "scale": scale,
        "new_width": new_width,
        "new_height": new_height,
        "x_offset": x_offset,
        "y_offset": y_offset,
    }


def resize_with_zero_padding(image, target_size, resize_parameters, is_mask=False):
    target_height, target_width = target_size
    scale = resize_parameters["scale"]
    new_width = resize_parameters["new_width"]
    new_height = resize_parameters["new_height"]
    x_offset = resize_parameters["x_offset"]
    y_offset = resize_parameters["y_offset"]

    if is_mask:
        interpolation_method = cv2.INTER_NEAREST
    else:
        interpolation_method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR

    resized_image = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation_method,
    )
    output_canvas = np.zeros((target_height, target_width), dtype=image.dtype)
    x_end = x_offset + new_width
    y_end = y_offset + new_height
    output_canvas[y_offset:y_end, x_offset:x_end] = resized_image
    return output_canvas


if not os.path.isdir(INPUT_DIR):
    raise FileNotFoundError(f"Input folder does not exist:\n{INPUT_DIR}")

input_files = sorted(
    filename
    for filename in os.listdir(INPUT_DIR)
    if filename.lower().endswith(VALID_EXTENSIONS)
)
if MAX_IMAGES is not None:
    input_files = input_files[:MAX_IMAGES]

print("Images selected:", len(input_files))

saved_count = 0
skipped_count = 0
csv_rows = []

for file_index, filename in enumerate(input_files, start=1):
    processing_start_time = time.perf_counter()
    input_path = os.path.join(INPUT_DIR, filename)
    original_image = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)

    if original_image is None:
        print("Skipped unreadable image:", filename)
        skipped_count += 1
        continue

    if original_image.ndim == 3:
        original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    original_image = convert_to_uint8(original_image)
    original_full_height, original_full_width = original_image.shape

    try:
        breast_mask = create_ddsm_breast_mask(
            original_image,
            threshold=BACKGROUND_THRESHOLD,
            border_fraction=BORDER_FRACTION,
        )
        if np.count_nonzero(breast_mask) == 0:
            print("No breast detected:", filename)
            skipped_count += 1
            continue

        cleaned_image = apply_breast_mask(original_image, breast_mask)
        cleaned_image, breast_mask, was_flipped = ensure_chest_wall_left(
            cleaned_image, breast_mask
        )
        cleaned_image, breast_mask = remove_scanner_frame_after_orientation(
            cleaned_image, breast_mask
        )
        cleaned_image, breast_mask = remove_left_vertical_scanner_line(
            cleaned_image,
            breast_mask,
            brightness_threshold=180,
            bright_fraction_threshold=0.60,
            search_fraction=0.12,
        )
        cleaned_image = cv2.bitwise_and(
            cleaned_image, cleaned_image, mask=breast_mask
        )

        cropped_image, cropped_mask = crop_to_breast(
            cleaned_image, breast_mask, margin_fraction=0.02
        )
        cropped_mask = np.where(cropped_mask > 0, 255, 0).astype(np.uint8)
        cropped_image[cropped_mask == 0] = 0
        cropped_height, cropped_width = cropped_image.shape
        cropped_aspect_ratio = cropped_width / cropped_height

        file_stem = os.path.splitext(filename)[0]
        output_filename = f"{file_stem}.png"
        cropped_image_path = os.path.join(
            CROPPED_IMAGE_OUTPUT_DIR, output_filename
        )
        cropped_mask_path = os.path.join(CROPPED_MASK_OUTPUT_DIR, output_filename)

        if not cv2.imwrite(cropped_image_path, cropped_image):
            raise IOError("Failed to save cropped image.")
        if not cv2.imwrite(cropped_mask_path, cropped_mask):
            raise IOError("Failed to save cropped mask.")

        resize_information = {}
        for target_size in TARGET_SIZES:
            resize_parameters = calculate_resize_parameters(
                cropped_image.shape, target_size
            )
            resized_image = resize_with_zero_padding(
                cropped_image,
                target_size=target_size,
                resize_parameters=resize_parameters,
                is_mask=False,
            )
            resized_mask = resize_with_zero_padding(
                cropped_mask,
                target_size=target_size,
                resize_parameters=resize_parameters,
                is_mask=True,
            )
            resized_mask = np.where(resized_mask > 0, 255, 0).astype(np.uint8)
            resized_image[resized_mask == 0] = 0

            image_path = os.path.join(
                RESOLUTION_FOLDERS[target_size]["images"], output_filename
            )
            mask_path = os.path.join(
                RESOLUTION_FOLDERS[target_size]["masks"], output_filename
            )

            if not cv2.imwrite(image_path, resized_image):
                raise IOError(f"Failed to save image for {target_size}.")
            if not cv2.imwrite(mask_path, resized_mask):
                raise IOError(f"Failed to save mask for {target_size}.")

            resize_information[target_size] = resize_parameters

        saved_count += 1
        processing_time = time.perf_counter() - processing_start_time

        row = {
            "original_filename": filename,
            "output_filename": output_filename,
            "original_width": original_full_width,
            "original_height": original_full_height,
            "cropped_width": cropped_width,
            "cropped_height": cropped_height,
            "cropped_aspect_ratio": cropped_aspect_ratio,
            "horizontally_flipped": was_flipped,
            "cropped_breast_pixels": int(np.count_nonzero(cropped_mask)),
            "processing_time_seconds": processing_time,
        }

        for target_size in TARGET_SIZES:
            target_height, target_width = target_size
            key = f"{target_height}x{target_width}"
            params = resize_information[target_size]
            row[f"{key}_scale"] = params["scale"]
            row[f"{key}_breast_width"] = params["new_width"]
            row[f"{key}_breast_height"] = params["new_height"]
            row[f"{key}_x_offset"] = params["x_offset"]
            row[f"{key}_y_offset"] = params["y_offset"]

        csv_rows.append(row)

        if saved_count <= 5:
            print(f"\nProcessed: {filename}")
            print("Horizontally flipped:", was_flipped)
            print("Original dimensions:", (original_full_width, original_full_height))
            print("Cropped dimensions:", (cropped_width, cropped_height))
            print("Cropped aspect ratio:", f"{cropped_aspect_ratio:.4f}")
            for target_size in TARGET_SIZES:
                params = resize_information[target_size]
                print(
                    f"{target_size[0]}x{target_size[1]} breast dimensions:",
                    (params["new_width"], params["new_height"]),
                )

        if file_index % 100 == 0 or file_index == len(input_files):
            print(f"Processed {file_index}/{len(input_files)} images...")

    except Exception as error:
        print(f"Skipped {filename}: {error}")
        skipped_count += 1

if csv_rows:
    fieldnames = list(csv_rows[0].keys())
    with open(CSV_OUTPUT_PATH, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    print("\nCSV report saved:", CSV_OUTPUT_PATH)
else:
    print("\nNo CSV report was created because no images were saved.")

print("\nProcessing completed.")
print("Images saved:", saved_count)
print("Images skipped:", skipped_count)
print("Cropped images:", CROPPED_IMAGE_OUTPUT_DIR)
print("Cropped masks:", CROPPED_MASK_OUTPUT_DIR)
for target_size in TARGET_SIZES:
    print(
        f"{target_size[0]}x{target_size[1]} images:",
        RESOLUTION_FOLDERS[target_size]["images"],
    )
    print(
        f"{target_size[0]}x{target_size[1]} masks:",
        RESOLUTION_FOLDERS[target_size]["masks"],
    )


# # Testing dataset cropped Breast Image  Mask Generation, and Multi-Resolution Resizing(192x192)

# In[2]:


import os
import cv2
import numpy as np



CROPPED_IMAGE_DIR = (
    r"D:\VIT model fusion\updated_simu\test\cropped_images_sim"
)

CROPPED_MASK_DIR = (
    r"D:\VIT model fusion\updated_simu\test\cropped_masks_sim"
)

OUTPUT_ROOT = (
    r"D:\VIT model fusion\updated_simu\test"
    r"\multi_resolution_outputs\192x192"
)

OUTPUT_IMAGE_DIR = os.path.join(
    OUTPUT_ROOT,
    "images"
)

OUTPUT_MASK_DIR = os.path.join(
    OUTPUT_ROOT,
    "masks"
)

os.makedirs(
    OUTPUT_IMAGE_DIR,
    exist_ok=True
)

os.makedirs(
    OUTPUT_MASK_DIR,
    exist_ok=True
)


# ============================================================
# SETTINGS
# ============================================================

TARGET_SIZE = (192, 192)

VALID_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
)


# ============================================================
# CALCULATE RESIZE PARAMETERS
# ============================================================

def calculate_resize_parameters(image_shape, target_size):

    original_height, original_width = image_shape

    target_height, target_width = target_size

    # Same scale factor for height and width
    # This preserves the aspect ratio
    scale = min(
        target_width / original_width,
        target_height / original_height
    )

    new_width = max(
        1,
        int(round(original_width * scale))
    )

    new_height = max(
        1,
        int(round(original_height * scale))
    )

    new_width = min(
        new_width,
        target_width
    )

    new_height = min(
        new_height,
        target_height
    )

    # Breast remains aligned to the left
    x_offset = 0

    # Zero padding is distributed vertically
    y_offset = (
        target_height - new_height
    ) // 2

    return {
        "scale": scale,
        "new_width": new_width,
        "new_height": new_height,
        "x_offset": x_offset,
        "y_offset": y_offset
    }



def resize_with_zero_padding(
    image,
    target_size,
    resize_parameters,
    is_mask=False
):

    target_height, target_width = target_size

    scale = resize_parameters["scale"]

    new_width = resize_parameters["new_width"]
    new_height = resize_parameters["new_height"]

    x_offset = resize_parameters["x_offset"]
    y_offset = resize_parameters["y_offset"]


    if is_mask:

        interpolation_method = cv2.INTER_NEAREST

    else:

        # Image interpolation
        interpolation_method = (
            cv2.INTER_AREA
            if scale < 1
            else cv2.INTER_LINEAR
        )

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation_method
    )

    # Create black 192x192 canvas
    output = np.zeros(
        (target_height, target_width),
        dtype=image.dtype
    )

    x_end = x_offset + new_width
    y_end = y_offset + new_height

    output[
        y_offset:y_end,
        x_offset:x_end
    ] = resized

    return output



image_files = sorted([
    filename
    for filename in os.listdir(CROPPED_IMAGE_DIR)
    if filename.lower().endswith(VALID_EXTENSIONS)
])

print(
    "Cropped images found:",
    len(image_files)
)




saved_count = 0
missing_masks = 0


for filename in image_files:

    image_path = os.path.join(
        CROPPED_IMAGE_DIR,
        filename
    )

    mask_path = os.path.join(
        CROPPED_MASK_DIR,
        filename
    )



    if not os.path.exists(mask_path):

        print(
            "Mask not found:",
            filename
        )

        missing_masks += 1

        continue




    image = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )




    mask = cv2.imread(
        mask_path,
        cv2.IMREAD_GRAYSCALE
    )


    if image is None or mask is None:

        print(
            "Could not read:",
            filename
        )

        continue




    if image.shape != mask.shape:

        print(
            "Image-mask shape mismatch:",
            filename,
            image.shape,
            mask.shape
        )

        continue




    resize_parameters = (
        calculate_resize_parameters(
            image.shape,
            TARGET_SIZE
        )
    )




    image_192 = resize_with_zero_padding(
        image,
        TARGET_SIZE,
        resize_parameters,
        is_mask=False
    )




    mask_192 = resize_with_zero_padding(
        mask,
        TARGET_SIZE,
        resize_parameters,
        is_mask=True
    )




    mask_192 = np.where(
        mask_192 > 0,
        255,
        0
    ).astype(np.uint8)




    image_192[
        mask_192 == 0
    ] = 0




    output_image_path = os.path.join(
        OUTPUT_IMAGE_DIR,
        filename
    )

    cv2.imwrite(
        output_image_path,
        image_192
    )




    output_mask_path = os.path.join(
        OUTPUT_MASK_DIR,
        filename
    )

    cv2.imwrite(
        output_mask_path,
        mask_192
    )


    saved_count += 1



print("\n===================================")

print("192x192 RESIZING COMPLETED")

print("===================================")

print(
    "Total pairs saved:",
    saved_count
)

print(
    "Missing masks:",
    missing_masks
)

print(
    "\n192x192 images:"
)

print(
    OUTPUT_IMAGE_DIR
)

print(
    "\n192x192 masks:"
)

print(
    OUTPUT_MASK_DIR
)


# # Resized Train Image Quality Metrics(192x192, 193x193, 224x224, 256x256) Compared with Cropped Images

# In[15]:


import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity



TRAIN_DIR = Path(
    r"D:\VIT model fusion\updated_simu\train"
)


REFERENCE_IMAGE_DIR = (
    TRAIN_DIR / "cropped_images_sim"
)

REFERENCE_MASK_DIR = (
    TRAIN_DIR / "cropped_masks_sim"
)

# Resized outputs
BASE_OUTPUT_DIR = (
    TRAIN_DIR / "multi_resolution_outputs"
)




CANDIDATE_RESOLUTIONS = [
    "192x192",
    "193x193",
    "224x224",
    "256x256",
]




INDIVIDUAL_CSV_PATH = (
    BASE_OUTPUT_DIR
    / "corrected_resolution_comparison_individual.csv"
)

SUMMARY_CSV_PATH = (
    BASE_OUTPUT_DIR
    / "corrected_resolution_comparison_summary.csv"
)


VALID_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
}

EPSILON = 1e-8




def list_image_files(folder):

    if not folder.exists():

        raise FileNotFoundError(
            f"Folder does not exist:\n{folder}"
        )

    return sorted(
        path.name
        for path in folder.iterdir()
        if (
            path.is_file()
            and path.suffix.lower() in VALID_EXTENSIONS
        )
    )


def read_grayscale(path):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:

        raise ValueError(
            f"Could not read image:\n{path}"
        )

    return image


def read_binary_mask(path):

    mask = read_grayscale(path)

    return (
        mask > 0
    ).astype(np.uint8)




def calculate_resize_parameters(
    reference_shape,
    target_size
):

    original_height, original_width = (
        reference_shape
    )

    target_height, target_width = (
        target_size
    )

    # SAME scale for width and height
    scale = min(
        target_width / original_width,
        target_height / original_height
    )

    new_width = max(
        1,
        int(
            round(
                original_width * scale
            )
        )
    )

    new_height = max(
        1,
        int(
            round(
                original_height * scale
            )
        )
    )

    new_width = min(
        new_width,
        target_width
    )

    new_height = min(
        new_height,
        target_height
    )

    # Same as your preprocessing code:
    # breast/cropped image aligned left
    x_offset = 0

    # vertically centered
    y_offset = (
        target_height - new_height
    ) // 2

    return {
        "scale": scale,
        "new_width": new_width,
        "new_height": new_height,
        "x_offset": x_offset,
        "y_offset": y_offset,
    }




def restore_candidate_to_reference_shape(
    candidate_image,
    candidate_mask,
    reference_shape,
    target_size
):

    resize_parameters = (
        calculate_resize_parameters(
            reference_shape,
            target_size
        )
    )

    new_width = (
        resize_parameters["new_width"]
    )

    new_height = (
        resize_parameters["new_height"]
    )

    x_offset = (
        resize_parameters["x_offset"]
    )

    y_offset = (
        resize_parameters["y_offset"]
    )


    x_end = (
        x_offset + new_width
    )

    y_end = (
        y_offset + new_height
    )


    candidate_unpadded = (
        candidate_image[
            y_offset:y_end,
            x_offset:x_end
        ]
    )

    mask_unpadded = (
        candidate_mask[
            y_offset:y_end,
            x_offset:x_end
        ]
    )



    reference_height, reference_width = (
        reference_shape
    )

    restored_image = cv2.resize(
        candidate_unpadded,
        (
            reference_width,
            reference_height
        ),
        interpolation=cv2.INTER_CUBIC
    )

    restored_mask = cv2.resize(
        mask_unpadded,
        (
            reference_width,
            reference_height
        ),
        interpolation=cv2.INTER_NEAREST
    )

    restored_mask = (
        restored_mask > 0
    ).astype(np.uint8)

    restored_image[
        restored_mask == 0
    ] = 0

    return (
        restored_image,
        restored_mask
    )


def masked_values(
    reference,
    candidate,
    evaluation_mask
):

    selected = (
        evaluation_mask > 0
    )

    return (
        reference[selected].astype(
            np.float64
        ),
        candidate[selected].astype(
            np.float64
        )
    )



def calculate_masked_mae(
    reference,
    candidate,
    evaluation_mask
):

    reference_values, candidate_values = (
        masked_values(
            reference,
            candidate,
            evaluation_mask
        )
    )

    if reference_values.size == 0:

        return float("nan")

    return float(
        np.mean(
            np.abs(
                reference_values
                - candidate_values
            )
        )
    )



def calculate_masked_pearson(
    reference,
    candidate,
    evaluation_mask
):

    reference_values, candidate_values = (
        masked_values(
            reference,
            candidate,
            evaluation_mask
        )
    )

    if reference_values.size == 0:

        return float("nan")

    if (
        np.std(reference_values) < EPSILON
        or
        np.std(candidate_values) < EPSILON
    ):

        return float("nan")

    return float(
        np.corrcoef(
            reference_values,
            candidate_values
        )[0, 1]
    )




def calculate_masked_psnr(
    reference,
    candidate,
    evaluation_mask
):

    reference_values, candidate_values = (
        masked_values(
            reference,
            candidate,
            evaluation_mask
        )
    )

    if reference_values.size == 0:

        return float("nan")

    mse = np.mean(
        (
            reference_values
            - candidate_values
        ) ** 2
    )

    if mse == 0:

        return float("inf")

    return float(
        10.0
        * np.log10(
            (255.0 ** 2) / mse
        )
    )


def calculate_masked_ssim(
    reference,
    candidate,
    evaluation_mask
):

    _, ssim_map = structural_similarity(
        reference,
        candidate,
        data_range=255,
        full=True
    )

    selected = (
        evaluation_mask > 0
    )

    if not np.any(selected):

        return float("nan")

    return float(
        np.mean(
            ssim_map[selected]
        )
    )



def calculate_dice(
    reference_mask,
    candidate_mask
):

    reference_boolean = (
        reference_mask > 0
    )

    candidate_boolean = (
        candidate_mask > 0
    )

    intersection = np.logical_and(
        reference_boolean,
        candidate_boolean
    ).sum()

    denominator = (
        reference_boolean.sum()
        + candidate_boolean.sum()
    )

    if denominator == 0:

        return 1.0

    return float(
        2.0
        * intersection
        / denominator
    )



def calculate_iou(
    reference_mask,
    candidate_mask
):

    reference_boolean = (
        reference_mask > 0
    )

    candidate_boolean = (
        candidate_mask > 0
    )

    intersection = np.logical_and(
        reference_boolean,
        candidate_boolean
    ).sum()

    union = np.logical_or(
        reference_boolean,
        candidate_boolean
    ).sum()

    if union == 0:

        return 1.0

    return float(
        intersection / union
    )




def calculate_area_error(
    reference_mask,
    candidate_mask
):

    reference_area = int(
        np.count_nonzero(
            reference_mask
        )
    )

    candidate_area = int(
        np.count_nonzero(
            candidate_mask
        )
    )

    if reference_area == 0:

        if candidate_area == 0:
            return 0.0

        return float("nan")

    return float(
        abs(
            candidate_area
            - reference_area
        )
        / reference_area
        * 100.0
    )




def evaluate_one_image(
    reference_image,
    reference_mask,
    candidate_image,
    candidate_mask,
    target_size
):

    if (
        reference_image.shape
        != reference_mask.shape
    ):

        raise ValueError(
            "Reference image and mask "
            "sizes do not match."
        )

    (
        restored_candidate_image,
        restored_candidate_mask
    ) = restore_candidate_to_reference_shape(
        candidate_image,
        candidate_mask,
        reference_image.shape,
        target_size
    )

    # Evaluate image-quality metrics
    # only inside original breast region
    evaluation_mask = (
        reference_mask
    )

    return {

        "ssim":
            calculate_masked_ssim(
                reference_image,
                restored_candidate_image,
                evaluation_mask
            ),

        "psnr_db":
            calculate_masked_psnr(
                reference_image,
                restored_candidate_image,
                evaluation_mask
            ),

        "mae":
            calculate_masked_mae(
                reference_image,
                restored_candidate_image,
                evaluation_mask
            ),

        "pearson_correlation":
            calculate_masked_pearson(
                reference_image,
                restored_candidate_image,
                evaluation_mask
            ),

        "mask_dice":
            calculate_dice(
                reference_mask,
                restored_candidate_mask
            ),

        "mask_iou":
            calculate_iou(
                reference_mask,
                restored_candidate_mask
            ),

        "breast_area_error_percent":
            calculate_area_error(
                reference_mask,
                restored_candidate_mask
            ),
    }




def create_summary_table(
    individual_results
):

    metrics = [
        "ssim",
        "psnr_db",
        "mae",
        "pearson_correlation",
        "mask_dice",
        "mask_iou",
        "breast_area_error_percent",
    ]

    rows = []

    for (
        resolution,
        group
    ) in individual_results.groupby(
        "candidate_resolution"
    ):

        for metric in metrics:

            values = pd.to_numeric(
                group[metric],
                errors="coerce"
            )

            values = values[
                np.isfinite(values)
            ]

            rows.append({

                "candidate_resolution":
                    resolution,

                "reference":
                    "original_cropped_breast",

                "metric":
                    metric,

                "number_of_images":
                    len(values),

                "mean":
                    float(values.mean())
                    if len(values)
                    else float("nan"),

                "standard_deviation":
                    float(
                        values.std(ddof=1)
                    )
                    if len(values) > 1
                    else float("nan"),

                "median":
                    float(values.median())
                    if len(values)
                    else float("nan"),

                "minimum":
                    float(values.min())
                    if len(values)
                    else float("nan"),

                "maximum":
                    float(values.max())
                    if len(values)
                    else float("nan"),
            })

    return pd.DataFrame(rows)



def main():

    reference_files = (
        list_image_files(
            REFERENCE_IMAGE_DIR
        )
    )

    reference_mask_files = set(
        list_image_files(
            REFERENCE_MASK_DIR
        )
    )

    if not reference_files:

        raise RuntimeError(
            "No cropped reference images found."
        )

    print(
        "Original cropped images found:",
        len(reference_files)
    )

    all_results = []

    skipped_count = 0



    for resolution in CANDIDATE_RESOLUTIONS:


        target_height, target_width = map(
            int,
            resolution.split("x")
        )

        target_size = (
            target_height,
            target_width
        )

        candidate_image_dir = (
            BASE_OUTPUT_DIR
            / resolution
            / "images"
        )

        candidate_mask_dir = (
            BASE_OUTPUT_DIR
            / resolution
            / "masks"
        )

        candidate_image_files = set(
            list_image_files(
                candidate_image_dir
            )
        )

        candidate_mask_files = set(
            list_image_files(
                candidate_mask_dir
            )
        )

        matched_files = [

            filename

            for filename
            in reference_files

            if (
                filename
                in reference_mask_files

                and filename
                in candidate_image_files

                and filename
                in candidate_mask_files
            )
        ]


        print(
            f"\n{resolution}: "
            f"{len(matched_files)} "
            f"matched files"
        )



        for index, filename in enumerate(
            matched_files,
            start=1
        ):

            try:

                reference_image = (
                    read_grayscale(
                        REFERENCE_IMAGE_DIR
                        / filename
                    )
                )

                reference_mask = (
                    read_binary_mask(
                        REFERENCE_MASK_DIR
                        / filename
                    )
                )

                candidate_image = (
                    read_grayscale(
                        candidate_image_dir
                        / filename
                    )
                )

                candidate_mask = (
                    read_binary_mask(
                        candidate_mask_dir
                        / filename
                    )
                )


                metrics = (
                    evaluate_one_image(
                        reference_image,
                        reference_mask,
                        candidate_image,
                        candidate_mask,
                        target_size
                    )
                )


                all_results.append({

                    "filename":
                        filename,

                    "candidate_resolution":
                        resolution,

                    "reference":
                        "original_cropped_breast",

                    **metrics
                })


                if (
                    index % 100 == 0
                    or
                    index == len(
                        matched_files
                    )
                ):

                    print(
                        f"Evaluated "
                        f"{index}/"
                        f"{len(matched_files)}"
                    )


            except Exception as error:

                skipped_count += 1

                print(
                    f"Skipped {filename} "
                    f"for {resolution}: "
                    f"{error}"
                )




    if not all_results:

        raise RuntimeError(
            "No successful comparisons."
        )


    individual_results = (
        pd.DataFrame(
            all_results
        )
    )


    individual_results.to_csv(
        INDIVIDUAL_CSV_PATH,
        index=False
    )


    summary_results = (
        create_summary_table(
            individual_results
        )
    )


    summary_results.to_csv(
        SUMMARY_CSV_PATH,
        index=False
    )



    mean_table = (
        individual_results
        .groupby(
            "candidate_resolution"
        )
        [
            [
                "ssim",
                "psnr_db",
                "mae",
                "pearson_correlation",
                "mask_dice",
                "mask_iou",
                "breast_area_error_percent",
            ]
        ]
        .mean()
        .round(6)
    )


    print(
        "\n================================="
    )

    print(
        "CORRECTED EVALUATION COMPLETED"
    )

    print(
        "================================="
    )

    print(
        "\nSuccessful comparisons:",
        len(individual_results)
    )

    print(
        "Skipped comparisons:",
        skipped_count
    )

    print(
        "\nMean results:"
    )

    print(
        mean_table
    )

    print(
        "\nIndividual CSV:"
    )

    print(
        INDIVIDUAL_CSV_PATH
    )

    print(
        "\nSummary CSV:"
    )

    print(
        SUMMARY_CSV_PATH
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()


# # Rename training resolution image (192x192) into out..1 + patient mapping record

# In[17]:


from pathlib import Path
import shutil
import re
import pandas as pd



# SOURCE 192x192 IMAGES AND MASKS


SOURCE_IMAGE_DIR = Path(
    r"D:\VIT model fusion\updated_simu\train"
    r"\multi_resolution_outputs\192x192\images"
)

SOURCE_MASK_DIR = Path(
    r"D:\VIT model fusion\updated_simu\train"
    r"\multi_resolution_outputs\192x192\masks"
)



# OUTPUT FOLDERS FOR RENAMED COPIES


COPY_BASE_DIR = Path(
    r"D:\VIT model fusion\updated_simu\train\Training_data"
)

COPY_IMAGE_DIR = COPY_BASE_DIR / "192x192_images"
COPY_MASK_DIR = COPY_BASE_DIR / "192x192_masks"

COPY_IMAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

COPY_MASK_DIR.mkdir(
    parents=True,
    exist_ok=True
)



# MAPPING CSV PATH


MAPPING_CSV_PATH = (
    COPY_BASE_DIR
    / "case_to_patient_mapping.csv"
)



# VALID IMAGE EXTENSIONS


VALID_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
)



# GET ALL 192x192 IMAGES


image_files = sorted([
    path
    for path in SOURCE_IMAGE_DIR.iterdir()
    if (
        path.is_file()
        and path.suffix.lower() in VALID_EXTENSIONS
    )
])

print(
    "Images found:",
    len(image_files)
)



# FIND IMAGE-MASK PAIRS


pairs = []
missing_masks = []

for image_path in image_files:

    mask_path = (
        SOURCE_MASK_DIR
        / image_path.name
    )

    if mask_path.exists():

        pairs.append(
            (
                image_path,
                mask_path
            )
        )

    else:

        missing_masks.append(
            image_path.name
        )



# SAFETY CHECK


if missing_masks:

    print(
        "\nMissing masks:"
    )

    for name in missing_masks[:20]:

        print(
            name
        )

    raise RuntimeError(
        f"{len(missing_masks)} images "
        f"do not have corresponding masks.\n"
        f"Nothing has been copied."
    )


print(
    "Matched image-mask pairs:",
    len(pairs)
)



# COPY, RENAME, AND SAVE PATIENT MAPPING


mapping = []


for i, (
    image_path,
    mask_path
) in enumerate(
    pairs,
    start=1
):


    # NEW CASE NAME


    new_name = (
        f"out_{i}.png"
    )




    match = re.search(
        r"(P_\d+)",
        image_path.name
    )

    if match is None:

        raise ValueError(
            f"Patient ID could not be extracted "
            f"from filename: {image_path.name}"
        )

    patient_id = (
        match.group(1)
    )


    # --------------------------------------------------------
    # NEW IMAGE PATH
    # --------------------------------------------------------

    new_image_path = (
        COPY_IMAGE_DIR
        / new_name
    )



    # NEW MASK PATH


    new_mask_path = (
        COPY_MASK_DIR
        / new_name
    )



    # COPY IMAGE


    shutil.copy2(
        image_path,
        new_image_path
    )



    # COPY MASK


    shutil.copy2(
        mask_path,
        new_mask_path
    )



    # RECORD CASE -> PATIENT MAPPING


    mapping.append({
        "case_id": i,
        "original_filename": image_path.name,
        "renamed_filename": new_name,
        "patient_id": patient_id
    })


    print(
        f"{image_path.name}"
        f"  -->  {new_name}"
        f"  -->  {patient_id}"
    )



# SAVE MAPPING CSV


mapping_df = pd.DataFrame(
    mapping
)

mapping_df.to_csv(
    MAPPING_CSV_PATH,
    index=False
)




print(
    "\n======================================"
)

print(
    "COPY AND RENAME COMPLETED"
)

print(
    "======================================"
)

print(
    "\nOriginal files modified: NO"
)

print(
    "Total image-mask pairs copied:",
    len(mapping_df)
)

print(
    "Unique patients:",
    mapping_df["patient_id"].nunique()
)

print(
    "\nFirst 10 mappings:"
)

print(
    mapping_df.head(10)
)

print(
    "\nRenamed image copies:"
)

print(
    COPY_IMAGE_DIR
)

print(
    "\nRenamed mask copies:"
)

print(
    COPY_MASK_DIR
)

print(
    "\nCase-to-patient mapping CSV:"
)

print(
    MAPPING_CSV_PATH
)


# # Rename training resolution image (256x256) into out..1 + patient mapping record

# In[18]:


from pathlib import Path
import shutil
import re
import pandas as pd



# SOURCE 192x192 IMAGES AND MASKS


SOURCE_IMAGE_DIR = Path(
    r"D:\VIT model fusion\updated_simu\train"
    r"\multi_resolution_outputs\256x256\images"
)

SOURCE_MASK_DIR = Path(
    r"D:\VIT model fusion\updated_simu\train"
    r"\multi_resolution_outputs\256x256\masks"
)



# OUTPUT FOLDERS FOR RENAMED COPIES


COPY_BASE_DIR = Path(
    r"D:\VIT model fusion\updated_simu\train\Training_data"
)

COPY_IMAGE_DIR = COPY_BASE_DIR / "256x256_images"
COPY_MASK_DIR = COPY_BASE_DIR / "256x256_masks"

COPY_IMAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

COPY_MASK_DIR.mkdir(
    parents=True,
    exist_ok=True
)



# MAPPING CSV PATH


MAPPING_CSV_PATH = (
    COPY_BASE_DIR
    / "case_to_patient_mapping_256.csv"
)



# VALID IMAGE EXTENSIONS


VALID_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
)



# GET ALL 192x192 IMAGES


image_files = sorted([
    path
    for path in SOURCE_IMAGE_DIR.iterdir()
    if (
        path.is_file()
        and path.suffix.lower() in VALID_EXTENSIONS
    )
])

print(
    "Images found:",
    len(image_files)
)



# FIND IMAGE-MASK PAIRS


pairs = []
missing_masks = []

for image_path in image_files:

    mask_path = (
        SOURCE_MASK_DIR
        / image_path.name
    )

    if mask_path.exists():

        pairs.append(
            (
                image_path,
                mask_path
            )
        )

    else:

        missing_masks.append(
            image_path.name
        )



# SAFETY CHECK


if missing_masks:

    print(
        "\nMissing masks:"
    )

    for name in missing_masks[:20]:

        print(
            name
        )

    raise RuntimeError(
        f"{len(missing_masks)} images "
        f"do not have corresponding masks.\n"
        f"Nothing has been copied."
    )


print(
    "Matched image-mask pairs:",
    len(pairs)
)



# COPY, RENAME, AND SAVE PATIENT MAPPING


mapping = []


for i, (
    image_path,
    mask_path
) in enumerate(
    pairs,
    start=1
):


    # NEW CASE NAME


    new_name = (
        f"out_{i}.png"
    )




    match = re.search(
        r"(P_\d+)",
        image_path.name
    )

    if match is None:

        raise ValueError(
            f"Patient ID could not be extracted "
            f"from filename: {image_path.name}"
        )

    patient_id = (
        match.group(1)
    )


    # --------------------------------------------------------
    # NEW IMAGE PATH
    # --------------------------------------------------------

    new_image_path = (
        COPY_IMAGE_DIR
        / new_name
    )



    # NEW MASK PATH


    new_mask_path = (
        COPY_MASK_DIR
        / new_name
    )



    # COPY IMAGE


    shutil.copy2(
        image_path,
        new_image_path
    )



    # COPY MASK


    shutil.copy2(
        mask_path,
        new_mask_path
    )



    # RECORD CASE -> PATIENT MAPPING


    mapping.append({
        "case_id": i,
        "original_filename": image_path.name,
        "renamed_filename": new_name,
        "patient_id": patient_id
    })


    print(
        f"{image_path.name}"
        f"  -->  {new_name}"
        f"  -->  {patient_id}"
    )



# SAVE MAPPING CSV


mapping_df = pd.DataFrame(
    mapping
)

mapping_df.to_csv(
    MAPPING_CSV_PATH,
    index=False
)




print(
    "\n======================================"
)

print(
    "COPY AND RENAME COMPLETED"
)

print(
    "======================================"
)

print(
    "\nOriginal files modified: NO"
)

print(
    "Total image-mask pairs copied:",
    len(mapping_df)
)

print(
    "Unique patients:",
    mapping_df["patient_id"].nunique()
)

print(
    "\nFirst 10 mappings:"
)

print(
    mapping_df.head(10)
)

print(
    "\nRenamed image copies:"
)

print(
    COPY_IMAGE_DIR
)

print(
    "\nRenamed mask copies:"
)

print(
    COPY_MASK_DIR
)

print(
    "\nCase-to-patient mapping CSV:"
)

print(
    MAPPING_CSV_PATH
)


#  # Rename testing resolution image (192x192 and 256x256) into out..1 + patient mapping record

# In[19]:


from pathlib import Path
import shutil
import re
import pandas as pd


# ============================================================
# BASE PATHS
# ============================================================

TEST_DIR = Path(
    r"D:\VIT model fusion\updated_simu\test"
)

SOURCE_BASE_DIR = (
    TEST_DIR / "multi_resolution_outputs"
)

COPY_BASE_DIR = (
    TEST_DIR / "Testing_data"
)

COPY_BASE_DIR.mkdir(
    parents=True,
    exist_ok=True
)




RESOLUTIONS = [
    "192x192",
    "256x256",
]


VALID_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
)

MASTER_IMAGE_DIR = (
    SOURCE_BASE_DIR
    / "192x192"
    / "images"
)

if not MASTER_IMAGE_DIR.exists():

    raise FileNotFoundError(
        f"Master image folder not found:\n"
        f"{MASTER_IMAGE_DIR}"
    )


master_files = sorted([
    path
    for path in MASTER_IMAGE_DIR.iterdir()
    if (
        path.is_file()
        and path.suffix.lower()
        in VALID_EXTENSIONS
    )
])


if len(master_files) == 0:

    raise RuntimeError(
        "No 192x192 test images found."
    )


print(
    "Master images found:",
    len(master_files)
)



mapping = []


for i, image_path in enumerate(
    master_files,
    start=1
):



    match = re.search(
        r"(P_\d+)",
        image_path.name
    )

    if match is None:

        raise ValueError(
            "Patient ID could not be extracted from:\n"
            f"{image_path.name}"
        )

    patient_id = match.group(1)

    new_name = f"out_{i}.png"


    mapping.append({

        "case_id":
            i,

        "original_filename":
            image_path.name,

        "renamed_filename":
            new_name,

        "patient_id":
            patient_id
    })


mapping_df = pd.DataFrame(
    mapping
)


# ============================================================
# PROCESS BOTH RESOLUTIONS
# ============================================================

for resolution in RESOLUTIONS:

    print(
        "\n======================================"
    )

    print(
        f"PROCESSING {resolution}"
    )

    print(
        "======================================"
    )


    # --------------------------------------------------------
    # SOURCE FOLDERS
    # --------------------------------------------------------

    source_image_dir = (
        SOURCE_BASE_DIR
        / resolution
        / "images"
    )

    source_mask_dir = (
        SOURCE_BASE_DIR
        / resolution
        / "masks"
    )


    if not source_image_dir.exists():

        raise FileNotFoundError(
            f"Image folder not found:\n"
            f"{source_image_dir}"
        )


    if not source_mask_dir.exists():

        raise FileNotFoundError(
            f"Mask folder not found:\n"
            f"{source_mask_dir}"
        )


    # --------------------------------------------------------
    # OUTPUT FOLDERS
    # --------------------------------------------------------

    copy_image_dir = (
        COPY_BASE_DIR
        / f"{resolution}_images"
    )

    copy_mask_dir = (
        COPY_BASE_DIR
        / f"{resolution}_masks"
    )


    copy_image_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    copy_mask_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # --------------------------------------------------------
    # COPY USING MASTER MAPPING
    # --------------------------------------------------------

    copied_count = 0


    for row in mapping:

        original_filename = (
            row["original_filename"]
        )

        new_name = (
            row["renamed_filename"]
        )


        source_image_path = (
            source_image_dir
            / original_filename
        )

        source_mask_path = (
            source_mask_dir
            / original_filename
        )



        if not source_image_path.exists():

            raise FileNotFoundError(
                f"\n{resolution} image missing:\n"
                f"{source_image_path}"
            )


        if not source_mask_path.exists():

            raise FileNotFoundError(
                f"\n{resolution} mask missing:\n"
                f"{source_mask_path}"
            )




        destination_image_path = (
            copy_image_dir
            / new_name
        )

        destination_mask_path = (
            copy_mask_dir
            / new_name
        )



        shutil.copy2(
            source_image_path,
            destination_image_path
        )

        shutil.copy2(
            source_mask_path,
            destination_mask_path
        )


        copied_count += 1


    print(
        f"{resolution} pairs copied:",
        copied_count
    )

    print(
        "Images saved in:"
    )

    print(
        copy_image_dir
    )

    print(
        "Masks saved in:"
    )

    print(
        copy_mask_dir
    )



MAPPING_CSV_PATH = (
    COPY_BASE_DIR
    / "case_to_patient_mapping_test.csv"
)


mapping_df.to_csv(
    MAPPING_CSV_PATH,
    index=False
)




print(
    "\n======================================"
)

print(
    "ALL RESOLUTIONS COMPLETED"
)

print(
    "======================================"
)


print(
    "\nNumber of cases:",
    len(mapping_df)
)

print(
    "Unique patients:",
    mapping_df["patient_id"].nunique()
)


print(
    "\nFirst 10 mappings:"
)

print(
    mapping_df.head(10)
)


print(
    "\nMapping CSV:"
)

print(
    MAPPING_CSV_PATH
)


# # Breast Region Analysis and Selection of Tumor Starting Points(192x192)training images

# In[2]:


from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans



TRAIN_DIR = Path(
    r"D:\VIT model fusion\updated_simu\train"
)

# 192x192 normalized training images
IMAGE_DIR = (
    TRAIN_DIR
    / "Training_data"
    / "192x192_images"
)

# Corresponding 192x192 breast masks
MASK_DIR = (
    TRAIN_DIR
    / "Training_data"
    / "192x192_masks"
)

# Analysis output folder
OUTPUT_DIR = (
    TRAIN_DIR
    /"Training_data"
    / "breast_location_analysis_192x192"
)


# Original training images will NOT be modified
VISUALIZATION_DIR = (
    OUTPUT_DIR
    / "visualization_192x192"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

VISUALIZATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

IMAGE_SIZE = 192

# Pixel must belong to breast in at least 80% of masks
OCCUPANCY_THRESHOLD = 0.80

# Number of MATLAB simulation starting points
NUMBER_OF_POINTS = 10

VALID_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
)


# ============================================================
# 1. LOAD TRAINING BREAST MASKS
# ============================================================

mask_files = sorted([
    path
    for path in MASK_DIR.iterdir()
    if (
        path.is_file()
        and path.suffix.lower() in VALID_EXTENSIONS
    )
])

print(
    "\nNumber of breast masks found:",
    len(mask_files)
)

if len(mask_files) == 0:
    raise RuntimeError(
        f"No masks found in:\n{MASK_DIR}"
    )

all_masks = []
valid_mask_names = []

for path in mask_files:

    mask = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:

        print(
            "Skipped unreadable mask:",
            path.name
        )

        continue

    if mask.shape != (
        IMAGE_SIZE,
        IMAGE_SIZE
    ):

        print(
            f"Skipped {path.name}: "
            f"shape = {mask.shape}"
        )

        continue

    binary_mask = (
        mask > 0
    ).astype(
        np.float32
    )

    all_masks.append(
        binary_mask
    )

    valid_mask_names.append(
        path.name
    )

if len(all_masks) == 0:

    raise RuntimeError(
        "No valid breast masks were loaded."
    )

all_masks = np.stack(
    all_masks,
    axis=0
)

print(
    "Loaded mask array shape:",
    all_masks.shape
)




occupancy_map = np.mean(
    all_masks,
    axis=0
)

np.save(
    OUTPUT_DIR
    / "average_breast_occupancy.npy",
    occupancy_map
)

print(
    "\nOccupancy minimum:",
    float(occupancy_map.min())
)

print(
    "Occupancy maximum:",
    float(occupancy_map.max())
)


# 3. SAVE OCCUPANCY HEATMAP


fig, ax = plt.subplots(
    figsize=(8, 7)
)

im = ax.imshow(
    occupancy_map,
    cmap="hot",
    origin="upper",
    vmin=0,
    vmax=1
)

fig.colorbar(
    im,
    ax=ax,
    label="Fraction of training breasts containing pixel"
)

ax.set_xlabel(
    "X coordinate"
)

ax.set_ylabel(
    "Y coordinate"
)

ax.set_title(
    "Average Breast Occupancy Map - 192x192"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "average_breast_occupancy_heatmap.png",
    dpi=300
)

plt.close(
    fig
)



# 4. CREATE COMMON BREAST REGION


common_region = (
    occupancy_map
    >= OCCUPANCY_THRESHOLD
).astype(
    np.uint8
)

common_pixel_count = int(
    np.count_nonzero(
        common_region
    )
)

print(
    "\nPixels in common breast region:",
    common_pixel_count
)

if common_pixel_count == 0:

    raise RuntimeError(
        "No common breast region was found. "
        "Try reducing OCCUPANCY_THRESHOLD."
    )

cv2.imwrite(
    str(
        OUTPUT_DIR
        / "common_breast_region.png"
    ),
    common_region * 255
)


# 5. COMMON REGION LIMITS


common_points = np.argwhere(
    common_region > 0
)


y_common = common_points[:, 0]
x_common = common_points[:, 1]

x_min = int(
    np.min(
        x_common
    )
)

x_max = int(
    np.max(
        x_common
    )
)

y_min = int(
    np.min(
        y_common
    )
)

y_max = int(
    np.max(
        y_common
    )
)

print(
    "\nCommon breast region limits:"
)

print(
    f"X: {x_min} to {x_max}"
)

print(
    f"Y: {y_min} to {y_max}"
)


# 6. CALCULATE BREAST CENTROIDS


centroids = []

for mask in all_masks:

    binary = (
        mask > 0
    ).astype(
        np.uint8
    )

    moments = cv2.moments(
        binary
    )

    if moments["m00"] > 0:

        cx = (
            moments["m10"]
            / moments["m00"]
        )

        cy = (
            moments["m01"]
            / moments["m00"]
        )

        centroids.append(
            [cx, cy]
        )

centroids = np.asarray(
    centroids,
    dtype=np.float32
)

mean_centroid = np.mean(
    centroids,
    axis=0
)

median_centroid = np.median(
    centroids,
    axis=0
)

std_centroid = np.std(
    centroids,
    axis=0,
    ddof=1
)

print(
    "\nBreast centroid statistics:"
)

print(
    f"Mean X = {mean_centroid[0]:.3f}"
)

print(
    f"Mean Y = {mean_centroid[1]:.3f}"
)

print(
    f"Median X = {median_centroid[0]:.3f}"
)

print(
    f"Median Y = {median_centroid[1]:.3f}"
)

print(
    f"STD X = {std_centroid[0]:.3f}"
)

print(
    f"STD Y = {std_centroid[1]:.3f}"
)



# 7. NORMALIZED MEAN LOCATION


mean_x_normalized = (
    mean_centroid[0]
    / (IMAGE_SIZE - 1)
)

mean_y_normalized = (
    mean_centroid[1]
    / (IMAGE_SIZE - 1)
)

print(
    "\nNormalized mean centroid:"
)

print(
    f"X = {mean_x_normalized:.4f}"
)

print(
    f"Y = {mean_y_normalized:.4f}"
)



# 8. DEFINE SAFE TRAPEZOID VERTICAL LIMITS



top_y = int(
    y_min
    + 0.20
    * (
        y_max - y_min
    )
)

bottom_y = int(
    y_min
    + 0.80
    * (
        y_max - y_min
    )
)

print(
    "\nTrapezoid vertical levels:"
)

print(
    "Top Y:",
    top_y
)

print(
    "Bottom Y:",
    bottom_y
)


# 9. CORRECTED FUNCTION TO FIND X LIMITS


def get_x_limits_at_y(
    region,
    y,
    window=3
):

    y_start = max(
        0,
        y - window
    )

    y_end = min(
        region.shape[0],
        y + window + 1
    )

    local_region = region[
        y_start:y_end,
        :
    ]

    # IMPORTANT FIX:
    # np.argwhere returns an Nx2 numpy array.
    # Columns are [y, x].
    points = np.argwhere(
        local_region > 0
    )

    if points.size == 0:
        return None

    local_x = points[:, 1]

    return (
        int(
            np.min(
                local_x
            )
        ),
        int(
            np.max(
                local_x
            )
        )
    )


# 10. FIND TOP AND BOTTOM X LIMITS


top_limits = get_x_limits_at_y(
    common_region,
    top_y
)

bottom_limits = get_x_limits_at_y(
    common_region,
    bottom_y
)

if (
    top_limits is None
    or bottom_limits is None
):

    raise RuntimeError(
        "Unable to construct the trapezoid."
    )

print(
    "\nTop X limits:",
    top_limits
)

print(
    "Bottom X limits:",
    bottom_limits
)



# 11. CREATE TRAPEZOID VERTICES


HORIZONTAL_MARGIN = 5

top_left_x = (
    top_limits[0]
    + HORIZONTAL_MARGIN
)

top_right_x = (
    top_limits[1]
    - HORIZONTAL_MARGIN
)

bottom_left_x = (
    bottom_limits[0]
    + HORIZONTAL_MARGIN
)

bottom_right_x = (
    bottom_limits[1]
    - HORIZONTAL_MARGIN
)


# Safety check
if top_left_x >= top_right_x:

    raise RuntimeError(
        "Top of trapezoid became invalid. "
        "Reduce HORIZONTAL_MARGIN."
    )

if bottom_left_x >= bottom_right_x:

    raise RuntimeError(
        "Bottom of trapezoid became invalid. "
        "Reduce HORIZONTAL_MARGIN."
    )


top_left = (
    top_left_x,
    top_y
)

top_right = (
    top_right_x,
    top_y
)

bottom_right = (
    bottom_right_x,
    bottom_y
)

bottom_left = (
    bottom_left_x,
    bottom_y
)

trapezoid_points = np.asarray(
    [
        top_left,
        top_right,
        bottom_right,
        bottom_left
    ],
    dtype=np.int32
)

print(
    "\nTrapezoid vertices:"
)

print(
    "Top-left:",
    top_left
)

print(
    "Top-right:",
    top_right
)

print(
    "Bottom-right:",
    bottom_right
)

print(
    "Bottom-left:",
    bottom_left
)


# 12. CREATE TRAPEZOID MASK


trapezoid_mask = np.zeros(
    (
        IMAGE_SIZE,
        IMAGE_SIZE
    ),
    dtype=np.uint8
)

cv2.fillPoly(
    trapezoid_mask,
    [trapezoid_points],
    1
)

# Only keep pixels that are also inside
# the common breast region.
safe_trapezoid = (
    trapezoid_mask
    * common_region
)

safe_pixel_count = int(
    np.count_nonzero(
        safe_trapezoid
    )
)

print(
    "\nPixels in safe trapezoid:",
    safe_pixel_count
)

if safe_pixel_count < NUMBER_OF_POINTS:

    raise RuntimeError(
        "Safe trapezoid contains fewer "
        "than 10 valid pixels."
    )

cv2.imwrite(
    str(
        OUTPUT_DIR
        / "safe_trapezoid.png"
    ),
    safe_trapezoid * 255
)



# 13. GET ALL VALID PIXELS INSIDE SAFE REGION


candidate_points = np.argwhere(
    safe_trapezoid > 0
)

# candidate_points currently = [y, x]
candidate_y = candidate_points[:, 0]
candidate_x = candidate_points[:, 1]

# Convert to [x, y] for KMeans and MATLAB interpretation
coordinates = np.column_stack(
    (
        candidate_x,
        candidate_y
    )
).astype(
    np.float32
)

print(
    "\nTotal valid candidate pixels:",
    len(coordinates)
)



# 14. SELECT EXACTLY 10 DISTRIBUTED POINTS USING KMEANS


kmeans = KMeans(
    n_clusters=NUMBER_OF_POINTS,
    random_state=42,
    n_init=20
)

kmeans.fit(
    coordinates
)

cluster_centers = (
    kmeans.cluster_centers_
)

selected_points = []

for center in cluster_centers:

    squared_distances = np.sum(
        (
            coordinates
            - center
        ) ** 2,
        axis=1
    )

    nearest_index = int(
        np.argmin(
            squared_distances
        )
    )

    nearest_valid_point = (
        coordinates[
            nearest_index
        ]
    )

    selected_points.append(
        nearest_valid_point
    )

selected_points = np.asarray(
    selected_points,
    dtype=np.int32
)

# Ensure unique coordinates
selected_points = np.unique(
    selected_points,
    axis=0
)

if (
    len(selected_points)
    != NUMBER_OF_POINTS
):

    raise RuntimeError(
        "KMeans produced duplicate selected points. "
        "Try a different random_state."
    )



# 15. SORT POINTS TOP-TO-BOTTOM THEN LEFT-TO-RIGHT


sort_order = np.lexsort(
    (
        selected_points[:, 0],
        selected_points[:, 1]
    )
)

selected_points = (
    selected_points[
        sort_order
    ]
)


# ============================================================
# 16. PRINT FINAL 10 POINTS
# ============================================================

print(
    "\n===================================="
)

print(
    "FINAL 10 STARTING POINTS"
)

print(
    "===================================="
)

for point_number, (
    x,
    y
) in enumerate(
    selected_points,
    start=1
):

    print(
        f"P{point_number}: "
        f"Python (X={x}, Y={y}) | "
        f"MATLAB (X={x+1}, Y={y+1})"
    )


# ============================================================
# 17. CALCULATE SUPPORT OF EACH POINT
# ============================================================

point_statistics = []

for point_number, (
    x,
    y
) in enumerate(
    selected_points,
    start=1
):

    inside_values = (
        all_masks[
            :,
            y,
            x
        ]
        > 0
    )

    number_inside = int(
        np.sum(
            inside_values
        )
    )

    fraction_inside = float(
        np.mean(
            inside_values
        )
    )

    point_statistics.append(
        {
            "point":
                f"P{point_number}",

            "x_python":
                int(x),

            "y_python":
                int(y),

            "x_matlab":
                int(x + 1),

            "y_matlab":
                int(y + 1),

            "x_normalized":
                float(
                    x
                    / (IMAGE_SIZE - 1)
                ),

            "y_normalized":
                float(
                    y
                    / (IMAGE_SIZE - 1)
                ),

            "occupancy_probability":
                float(
                    occupancy_map[
                        y,
                        x
                    ]
                ),

            "number_of_training_breasts_containing_point":
                number_inside,

            "percentage_of_training_breasts_containing_point":
                fraction_inside
                * 100.0
        }
    )

point_df = pd.DataFrame(
    point_statistics
)

point_df.to_csv(
    OUTPUT_DIR
    / "10_matlab_starting_points.csv",
    index=False
)

print(
    "\nPoint statistics:"
)

print(
    point_df.to_string(
        index=False
    )
)



# 18. OVERALL OCCUPANCY MAP WITH 10 POINTS


fig, ax = plt.subplots(
    figsize=(9, 8)
)

ax.imshow(
    occupancy_map,
    cmap="gray",
    origin="upper",
    vmin=0,
    vmax=1
)

closed_trapezoid = np.vstack(
    (
        trapezoid_points,
        trapezoid_points[0]
    )
)

ax.plot(
    closed_trapezoid[:, 0],
    closed_trapezoid[:, 1],
    linewidth=2,
    label="Safe trapezoid"
)

ax.scatter(
    selected_points[:, 0],
    selected_points[:, 1],
    s=90,
    marker="o",
    facecolors="none",
    edgecolors="red",
    linewidths=2,
    label="Selected starting points"
)

for i, (
    x,
    y
) in enumerate(
    selected_points,
    start=1
):

    ax.annotate(
        f"P{i}",
        (
            x,
            y
        ),
        xytext=(5, -5),
        textcoords="offset points",
        fontsize=9
    )

ax.scatter(
    mean_centroid[0],
    mean_centroid[1],
    s=130,
    marker="x",
    linewidths=3,
    label="Mean breast centroid"
)

ax.set_xlim(
    0,
    IMAGE_SIZE - 1
)

ax.set_ylim(
    IMAGE_SIZE - 1,
    0
)

ax.set_xlabel(
    "X coordinate"
)

ax.set_ylabel(
    "Y coordinate"
)

ax.set_title(
    "10 Representative MATLAB Simulation Starting Points"
)

ax.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "10_selected_starting_points.png",
    dpi=300
)

plt.close(
    fig
)



# 19. READ ALL TRAINING IMAGES


image_files = sorted([
    path
    for path in IMAGE_DIR.iterdir()
    if (
        path.is_file()
        and path.suffix.lower() in VALID_EXTENSIONS
    )
])

print(
    "\nTraining images found:",
    len(image_files)
)


# 20. CREATE VISUALIZATION FOR EVERY TRAINING IMAGE

saved_visualizations = 0
skipped_visualizations = 0

individual_point_records = []

for image_number, image_path in enumerate(
    image_files,
    start=1
):

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:

        print(
            "Skipped unreadable image:",
            image_path.name
        )

        skipped_visualizations += 1
        continue

    if image.shape != (
        IMAGE_SIZE,
        IMAGE_SIZE
    ):

        print(
            f"Skipped {image_path.name}: "
            f"shape = {image.shape}"
        )

        skipped_visualizations += 1
        continue



    # FIND MATCHING MASK

    mask_path = (
        MASK_DIR
        / image_path.name
    )

    if not mask_path.exists():

        print(
            "No corresponding mask for:",
            image_path.name
        )

        skipped_visualizations += 1
        continue

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:

        print(
            "Unreadable mask:",
            mask_path.name
        )

        skipped_visualizations += 1
        continue

    binary_mask = (
        mask > 0
    )



    # CREATE FIGURE COPY

    fig, ax = plt.subplots(
        figsize=(7, 7)
    )

    ax.imshow(
        image,
        cmap="gray",
        origin="upper"
    )



    # PLOT P1-P10
    #
    # GREEN = inside this individual breast
    # RED   = outside this individual breast
    # ========================================================

    inside_count = 0

    for point_number, (
        x,
        y
    ) in enumerate(
        selected_points,
        start=1
    ):

        inside_breast = bool(
            binary_mask[
                y,
                x
            ]
        )

        if inside_breast:

            point_color = "lime"
            inside_count += 1

        else:

            point_color = "red"

        ax.scatter(
            x,
            y,
            s=70,
            marker="o",
            facecolors="none",
            edgecolors=point_color,
            linewidths=2
        )

        ax.annotate(
            f"P{point_number}",
            (
                x,
                y
            ),
            xytext=(4, -5),
            textcoords="offset points",
            fontsize=8,
            color=point_color,
            fontweight="bold"
        )

        individual_point_records.append(
            {
                "image":
                    image_path.name,

                "point":
                    f"P{point_number}",

                "x_python":
                    int(x),

                "y_python":
                    int(y),

                "x_matlab":
                    int(x + 1),

                "y_matlab":
                    int(y + 1),

                "inside_breast":
                    inside_breast
            }
        )


    # ========================================================
    # FORMAT FIGURE
    # ========================================================

    ax.set_xlim(
        0,
        IMAGE_SIZE - 1
    )

    ax.set_ylim(
        IMAGE_SIZE - 1,
        0
    )

    ax.set_xlabel(
        "X coordinate"
    )

    ax.set_ylabel(
        "Y coordinate"
    )

    ax.set_title(
        f"{image_path.name}\n"
        f"{inside_count}/10 points inside breast"
    )


    # Legend
    ax.scatter(
        [],
        [],
        facecolors="none",
        edgecolors="lime",
        s=70,
        linewidths=2,
        label="Inside breast"
    )

    ax.scatter(
        [],
        [],
        facecolors="none",
        edgecolors="red",
        s=70,
        linewidths=2,
        label="Outside breast"
    )

    ax.legend(
        loc="upper right",
        fontsize=8
    )

    plt.tight_layout()


    # ========================================================
    # SAVE ONLY TO VISUALIZATION FOLDER
    # ========================================================
    visualization_path = (
        VISUALIZATION_DIR
        / f"out_{image_number}.png"
    ) 

    plt.savefig(
        visualization_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(
        fig
    )

    saved_visualizations += 1


    if (
        image_number % 100 == 0
        or image_number
        == len(image_files)
    ):

        print(
            f"Processed "
            f"{image_number}/"
            f"{len(image_files)} "
            f"training images"
        )


# ============================================================
# 21. SAVE POINT VALIDITY FOR EVERY IMAGE
# ============================================================

individual_point_df = pd.DataFrame(
    individual_point_records
)

individual_point_df.to_csv(
    OUTPUT_DIR
    / "point_validity_for_every_training_image.csv",
    index=False
)


# ============================================================
# 22. SAVE SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    {
        "parameter": [
            "number_of_training_masks",
            "image_width",
            "image_height",
            "occupancy_threshold",
            "common_region_pixels",
            "safe_trapezoid_pixels",
            "number_of_selected_points",
            "mean_centroid_x",
            "mean_centroid_y",
            "median_centroid_x",
            "median_centroid_y",
            "std_centroid_x",
            "std_centroid_y",
            "normalized_mean_x",
            "normalized_mean_y"
        ],

        "value": [
            len(all_masks),
            IMAGE_SIZE,
            IMAGE_SIZE,
            OCCUPANCY_THRESHOLD,
            common_pixel_count,
            safe_pixel_count,
            NUMBER_OF_POINTS,
            mean_centroid[0],
            mean_centroid[1],
            median_centroid[0],
            median_centroid[1],
            std_centroid[0],
            std_centroid[1],
            mean_x_normalized,
            mean_y_normalized
        ]
    }
)

summary_df.to_csv(
    OUTPUT_DIR
    / "breast_location_summary.csv",
    index=False
)


# ============================================================
# 23. FINISHED
# ============================================================

print(
    "\n=========================================="
)

print(
    "ANALYSIS COMPLETED"
)

print(
    "=========================================="
)

print(
    "\nOriginal training images modified: NO"
)

print(
    "\nOriginal training image folder:"
)

print(
    IMAGE_DIR
)

print(
    "\nSeparate visualization folder:"
)

print(
    VISUALIZATION_DIR
)

print(
    "\nVisualizations saved:",
    saved_visualizations
)

print(
    "Visualizations skipped:",
    skipped_visualizations
)

print(
    "\nSelected points CSV:"
)

print(
    OUTPUT_DIR
    / "10_matlab_starting_points.csv"
)

print(
    "\nImage-by-image validity CSV:"
)

print(
    OUTPUT_DIR
    / "point_validity_for_every_training_image.csv"
)

print(
    "\nOverall selected-point figure:"
)

print(
    OUTPUT_DIR
    / "10_selected_starting_points.png"
)


# # Breast Region Analysis and Selection of Tumor Starting Points(256x256)

# In[1]:


from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans



TRAIN_DIR = Path(
    r"D:\VIT model fusion\updated_simu\train"
)

# 256x256 normalized training images
IMAGE_DIR = (
    TRAIN_DIR
    / "Training_data"
    / "256x256_images"
)


MASK_DIR = (
    TRAIN_DIR
    / "Training_data"
    / "256x256_masks"
)

# Analysis output folder
OUTPUT_DIR = (
    TRAIN_DIR
    /"Training_data"
    / "breast_location_analysis_256x256"
)


# Original training images will NOT be modified
VISUALIZATION_DIR = (
    OUTPUT_DIR
    / "visualization_256x256"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

VISUALIZATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

IMAGE_SIZE = 256

# Pixel must belong to breast in at least 80% of masks
OCCUPANCY_THRESHOLD = 0.80

# Number of MATLAB simulation starting points
NUMBER_OF_POINTS = 10

VALID_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
)


# ============================================================
# 1. LOAD TRAINING BREAST MASKS
# ============================================================

mask_files = sorted([
    path
    for path in MASK_DIR.iterdir()
    if (
        path.is_file()
        and path.suffix.lower() in VALID_EXTENSIONS
    )
])

print(
    "\nNumber of breast masks found:",
    len(mask_files)
)

if len(mask_files) == 0:
    raise RuntimeError(
        f"No masks found in:\n{MASK_DIR}"
    )

all_masks = []
valid_mask_names = []

for path in mask_files:

    mask = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:

        print(
            "Skipped unreadable mask:",
            path.name
        )

        continue

    if mask.shape != (
        IMAGE_SIZE,
        IMAGE_SIZE
    ):

        print(
            f"Skipped {path.name}: "
            f"shape = {mask.shape}"
        )

        continue

    binary_mask = (
        mask > 0
    ).astype(
        np.float32
    )

    all_masks.append(
        binary_mask
    )

    valid_mask_names.append(
        path.name
    )

if len(all_masks) == 0:

    raise RuntimeError(
        "No valid breast masks were loaded."
    )

all_masks = np.stack(
    all_masks,
    axis=0
)

print(
    "Loaded mask array shape:",
    all_masks.shape
)




occupancy_map = np.mean(
    all_masks,
    axis=0
)

np.save(
    OUTPUT_DIR
    / "average_breast_occupancy.npy",
    occupancy_map
)

print(
    "\nOccupancy minimum:",
    float(occupancy_map.min())
)

print(
    "Occupancy maximum:",
    float(occupancy_map.max())
)


# 3. SAVE OCCUPANCY HEATMAP


fig, ax = plt.subplots(
    figsize=(8, 7)
)

im = ax.imshow(
    occupancy_map,
    cmap="hot",
    origin="upper",
    vmin=0,
    vmax=1
)

fig.colorbar(
    im,
    ax=ax,
    label="Fraction of training breasts containing pixel"
)

ax.set_xlabel(
    "X coordinate"
)

ax.set_ylabel(
    "Y coordinate"
)

ax.set_title(
    "Average Breast Occupancy Map_256x256"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "average_breast_occupancy_heatmap.png",
    dpi=300
)

plt.close(
    fig
)



# 4. CREATE COMMON BREAST REGION


common_region = (
    occupancy_map
    >= OCCUPANCY_THRESHOLD
).astype(
    np.uint8
)

common_pixel_count = int(
    np.count_nonzero(
        common_region
    )
)

print(
    "\nPixels in common breast region:",
    common_pixel_count
)

if common_pixel_count == 0:

    raise RuntimeError(
        "No common breast region was found. "
        "Try reducing OCCUPANCY_THRESHOLD."
    )

cv2.imwrite(
    str(
        OUTPUT_DIR
        / "common_breast_region.png"
    ),
    common_region * 255
)


# 5. COMMON REGION LIMITS


common_points = np.argwhere(
    common_region > 0
)


y_common = common_points[:, 0]
x_common = common_points[:, 1]

x_min = int(
    np.min(
        x_common
    )
)

x_max = int(
    np.max(
        x_common
    )
)

y_min = int(
    np.min(
        y_common
    )
)

y_max = int(
    np.max(
        y_common
    )
)

print(
    "\nCommon breast region limits:"
)

print(
    f"X: {x_min} to {x_max}"
)

print(
    f"Y: {y_min} to {y_max}"
)


# 6. CALCULATE BREAST CENTROIDS


centroids = []

for mask in all_masks:

    binary = (
        mask > 0
    ).astype(
        np.uint8
    )

    moments = cv2.moments(
        binary
    )

    if moments["m00"] > 0:

        cx = (
            moments["m10"]
            / moments["m00"]
        )

        cy = (
            moments["m01"]
            / moments["m00"]
        )

        centroids.append(
            [cx, cy]
        )

centroids = np.asarray(
    centroids,
    dtype=np.float32
)

mean_centroid = np.mean(
    centroids,
    axis=0
)

median_centroid = np.median(
    centroids,
    axis=0
)

std_centroid = np.std(
    centroids,
    axis=0,
    ddof=1
)

print(
    "\nBreast centroid statistics:"
)

print(
    f"Mean X = {mean_centroid[0]:.3f}"
)

print(
    f"Mean Y = {mean_centroid[1]:.3f}"
)

print(
    f"Median X = {median_centroid[0]:.3f}"
)

print(
    f"Median Y = {median_centroid[1]:.3f}"
)

print(
    f"STD X = {std_centroid[0]:.3f}"
)

print(
    f"STD Y = {std_centroid[1]:.3f}"
)



# 7. NORMALIZED MEAN LOCATION


mean_x_normalized = (
    mean_centroid[0]
    / (IMAGE_SIZE - 1)
)

mean_y_normalized = (
    mean_centroid[1]
    / (IMAGE_SIZE - 1)
)

print(
    "\nNormalized mean centroid:"
)

print(
    f"X = {mean_x_normalized:.4f}"
)

print(
    f"Y = {mean_y_normalized:.4f}"
)



# 8. DEFINE SAFE TRAPEZOID VERTICAL LIMITS



top_y = int(
    y_min
    + 0.20
    * (
        y_max - y_min
    )
)

bottom_y = int(
    y_min
    + 0.80
    * (
        y_max - y_min
    )
)

print(
    "\nTrapezoid vertical levels:"
)

print(
    "Top Y:",
    top_y
)

print(
    "Bottom Y:",
    bottom_y
)


# 9. CORRECTED FUNCTION TO FIND X LIMITS


def get_x_limits_at_y(
    region,
    y,
    window=3
):

    y_start = max(
        0,
        y - window
    )

    y_end = min(
        region.shape[0],
        y + window + 1
    )

    local_region = region[
        y_start:y_end,
        :
    ]

    # IMPORTANT FIX:
    # np.argwhere returns an Nx2 numpy array.
    # Columns are [y, x].
    points = np.argwhere(
        local_region > 0
    )

    if points.size == 0:
        return None

    local_x = points[:, 1]

    return (
        int(
            np.min(
                local_x
            )
        ),
        int(
            np.max(
                local_x
            )
        )
    )


# 10. FIND TOP AND BOTTOM X LIMITS


top_limits = get_x_limits_at_y(
    common_region,
    top_y
)

bottom_limits = get_x_limits_at_y(
    common_region,
    bottom_y
)

if (
    top_limits is None
    or bottom_limits is None
):

    raise RuntimeError(
        "Unable to construct the trapezoid."
    )

print(
    "\nTop X limits:",
    top_limits
)

print(
    "Bottom X limits:",
    bottom_limits
)



# 11. CREATE TRAPEZOID VERTICES


HORIZONTAL_MARGIN = 5

top_left_x = (
    top_limits[0]
    + HORIZONTAL_MARGIN
)

top_right_x = (
    top_limits[1]
    - HORIZONTAL_MARGIN
)

bottom_left_x = (
    bottom_limits[0]
    + HORIZONTAL_MARGIN
)

bottom_right_x = (
    bottom_limits[1]
    - HORIZONTAL_MARGIN
)


# Safety check
if top_left_x >= top_right_x:

    raise RuntimeError(
        "Top of trapezoid became invalid. "
        "Reduce HORIZONTAL_MARGIN."
    )

if bottom_left_x >= bottom_right_x:

    raise RuntimeError(
        "Bottom of trapezoid became invalid. "
        "Reduce HORIZONTAL_MARGIN."
    )


top_left = (
    top_left_x,
    top_y
)

top_right = (
    top_right_x,
    top_y
)

bottom_right = (
    bottom_right_x,
    bottom_y
)

bottom_left = (
    bottom_left_x,
    bottom_y
)

trapezoid_points = np.asarray(
    [
        top_left,
        top_right,
        bottom_right,
        bottom_left
    ],
    dtype=np.int32
)

print(
    "\nTrapezoid vertices:"
)

print(
    "Top-left:",
    top_left
)

print(
    "Top-right:",
    top_right
)

print(
    "Bottom-right:",
    bottom_right
)

print(
    "Bottom-left:",
    bottom_left
)


# 12. CREATE TRAPEZOID MASK


trapezoid_mask = np.zeros(
    (
        IMAGE_SIZE,
        IMAGE_SIZE
    ),
    dtype=np.uint8
)

cv2.fillPoly(
    trapezoid_mask,
    [trapezoid_points],
    1
)

# Only keep pixels that are also inside
# the common breast region.
safe_trapezoid = (
    trapezoid_mask
    * common_region
)

safe_pixel_count = int(
    np.count_nonzero(
        safe_trapezoid
    )
)

print(
    "\nPixels in safe trapezoid:",
    safe_pixel_count
)

if safe_pixel_count < NUMBER_OF_POINTS:

    raise RuntimeError(
        "Safe trapezoid contains fewer "
        "than 10 valid pixels."
    )

cv2.imwrite(
    str(
        OUTPUT_DIR
        / "safe_trapezoid.png"
    ),
    safe_trapezoid * 255
)



# 13. GET ALL VALID PIXELS INSIDE SAFE REGION


candidate_points = np.argwhere(
    safe_trapezoid > 0
)

# candidate_points currently = [y, x]
candidate_y = candidate_points[:, 0]
candidate_x = candidate_points[:, 1]

# Convert to [x, y] for KMeans and MATLAB interpretation
coordinates = np.column_stack(
    (
        candidate_x,
        candidate_y
    )
).astype(
    np.float32
)

print(
    "\nTotal valid candidate pixels:",
    len(coordinates)
)



# 14. SELECT EXACTLY 10 DISTRIBUTED POINTS USING KMEANS


kmeans = KMeans(
    n_clusters=NUMBER_OF_POINTS,
    random_state=42,
    n_init=20
)

kmeans.fit(
    coordinates
)

cluster_centers = (
    kmeans.cluster_centers_
)

selected_points = []

for center in cluster_centers:

    squared_distances = np.sum(
        (
            coordinates
            - center
        ) ** 2,
        axis=1
    )

    nearest_index = int(
        np.argmin(
            squared_distances
        )
    )

    nearest_valid_point = (
        coordinates[
            nearest_index
        ]
    )

    selected_points.append(
        nearest_valid_point
    )

selected_points = np.asarray(
    selected_points,
    dtype=np.int32
)

# Ensure unique coordinates
selected_points = np.unique(
    selected_points,
    axis=0
)

if (
    len(selected_points)
    != NUMBER_OF_POINTS
):

    raise RuntimeError(
        "KMeans produced duplicate selected points. "
        "Try a different random_state."
    )



# 15. SORT POINTS TOP-TO-BOTTOM THEN LEFT-TO-RIGHT


sort_order = np.lexsort(
    (
        selected_points[:, 0],
        selected_points[:, 1]
    )
)

selected_points = (
    selected_points[
        sort_order
    ]
)


# ============================================================
# 16. PRINT FINAL 10 POINTS
# ============================================================

print(
    "\n===================================="
)

print(
    "FINAL 10 STARTING POINTS"
)

print(
    "===================================="
)

for point_number, (
    x,
    y
) in enumerate(
    selected_points,
    start=1
):

    print(
        f"P{point_number}: "
        f"Python (X={x}, Y={y}) | "
        f"MATLAB (X={x+1}, Y={y+1})"
    )


# ============================================================
# 17. CALCULATE SUPPORT OF EACH POINT
# ============================================================

point_statistics = []

for point_number, (
    x,
    y
) in enumerate(
    selected_points,
    start=1
):

    inside_values = (
        all_masks[
            :,
            y,
            x
        ]
        > 0
    )

    number_inside = int(
        np.sum(
            inside_values
        )
    )

    fraction_inside = float(
        np.mean(
            inside_values
        )
    )

    point_statistics.append(
        {
            "point":
                f"P{point_number}",

            "x_python":
                int(x),

            "y_python":
                int(y),

            "x_matlab":
                int(x + 1),

            "y_matlab":
                int(y + 1),

            "x_normalized":
                float(
                    x
                    / (IMAGE_SIZE - 1)
                ),

            "y_normalized":
                float(
                    y
                    / (IMAGE_SIZE - 1)
                ),

            "occupancy_probability":
                float(
                    occupancy_map[
                        y,
                        x
                    ]
                ),

            "number_of_training_breasts_containing_point":
                number_inside,

            "percentage_of_training_breasts_containing_point":
                fraction_inside
                * 100.0
        }
    )

point_df = pd.DataFrame(
    point_statistics
)

point_df.to_csv(
    OUTPUT_DIR
    / "10_matlab_starting_points.csv",
    index=False
)

print(
    "\nPoint statistics:"
)

print(
    point_df.to_string(
        index=False
    )
)



# 18. OVERALL OCCUPANCY MAP WITH 10 POINTS


fig, ax = plt.subplots(
    figsize=(9, 8)
)

ax.imshow(
    occupancy_map,
    cmap="gray",
    origin="upper",
    vmin=0,
    vmax=1
)

closed_trapezoid = np.vstack(
    (
        trapezoid_points,
        trapezoid_points[0]
    )
)

ax.plot(
    closed_trapezoid[:, 0],
    closed_trapezoid[:, 1],
    linewidth=2,
    label="Safe trapezoid"
)

ax.scatter(
    selected_points[:, 0],
    selected_points[:, 1],
    s=90,
    marker="o",
    facecolors="none",
    edgecolors="red",
    linewidths=2,
    label="Selected starting points"
)

for i, (
    x,
    y
) in enumerate(
    selected_points,
    start=1
):

    ax.annotate(
        f"P{i}",
        (
            x,
            y
        ),
        xytext=(5, -5),
        textcoords="offset points",
        fontsize=9
    )

ax.scatter(
    mean_centroid[0],
    mean_centroid[1],
    s=130,
    marker="x",
    linewidths=3,
    label="Mean breast centroid"
)

ax.set_xlim(
    0,
    IMAGE_SIZE - 1
)

ax.set_ylim(
    IMAGE_SIZE - 1,
    0
)

ax.set_xlabel(
    "X coordinate"
)

ax.set_ylabel(
    "Y coordinate"
)

ax.set_title(
    "10 Representative MATLAB Simulation Starting Points"
)

ax.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "10_selected_starting_points.png",
    dpi=300
)

plt.close(
    fig
)



# 19. READ ALL TRAINING IMAGES


image_files = sorted([
    path
    for path in IMAGE_DIR.iterdir()
    if (
        path.is_file()
        and path.suffix.lower() in VALID_EXTENSIONS
    )
])

print(
    "\nTraining images found:",
    len(image_files)
)


# 20. CREATE VISUALIZATION FOR EVERY TRAINING IMAGE

saved_visualizations = 0
skipped_visualizations = 0

individual_point_records = []

for image_number, image_path in enumerate(
    image_files,
    start=1
):

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:

        print(
            "Skipped unreadable image:",
            image_path.name
        )

        skipped_visualizations += 1
        continue

    if image.shape != (
        IMAGE_SIZE,
        IMAGE_SIZE
    ):

        print(
            f"Skipped {image_path.name}: "
            f"shape = {image.shape}"
        )

        skipped_visualizations += 1
        continue



    # FIND MATCHING MASK

    mask_path = (
        MASK_DIR
        / image_path.name
    )

    if not mask_path.exists():

        print(
            "No corresponding mask for:",
            image_path.name
        )

        skipped_visualizations += 1
        continue

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:

        print(
            "Unreadable mask:",
            mask_path.name
        )

        skipped_visualizations += 1
        continue

    binary_mask = (
        mask > 0
    )



    # CREATE FIGURE COPY

    fig, ax = plt.subplots(
        figsize=(7, 7)
    )

    ax.imshow(
        image,
        cmap="gray",
        origin="upper"
    )



    # PLOT P1-P10
    #
    # GREEN = inside this individual breast
    # RED   = outside this individual breast
    # ========================================================

    inside_count = 0

    for point_number, (
        x,
        y
    ) in enumerate(
        selected_points,
        start=1
    ):

        inside_breast = bool(
            binary_mask[
                y,
                x
            ]
        )

        if inside_breast:

            point_color = "lime"
            inside_count += 1

        else:

            point_color = "red"

        ax.scatter(
            x,
            y,
            s=70,
            marker="o",
            facecolors="none",
            edgecolors=point_color,
            linewidths=2
        )

        ax.annotate(
            f"P{point_number}",
            (
                x,
                y
            ),
            xytext=(4, -5),
            textcoords="offset points",
            fontsize=8,
            color=point_color,
            fontweight="bold"
        )

        individual_point_records.append(
            {
                "image":
                    image_path.name,

                "point":
                    f"P{point_number}",

                "x_python":
                    int(x),

                "y_python":
                    int(y),

                "x_matlab":
                    int(x + 1),

                "y_matlab":
                    int(y + 1),

                "inside_breast":
                    inside_breast
            }
        )


    # ========================================================
    # FORMAT FIGURE
    # ========================================================

    ax.set_xlim(
        0,
        IMAGE_SIZE - 1
    )

    ax.set_ylim(
        IMAGE_SIZE - 1,
        0
    )

    ax.set_xlabel(
        "X coordinate"
    )

    ax.set_ylabel(
        "Y coordinate"
    )

    ax.set_title(
        f"{image_path.name}\n"
        f"{inside_count}/10 points inside breast"
    )


    # Legend
    ax.scatter(
        [],
        [],
        facecolors="none",
        edgecolors="lime",
        s=70,
        linewidths=2,
        label="Inside breast"
    )

    ax.scatter(
        [],
        [],
        facecolors="none",
        edgecolors="red",
        s=70,
        linewidths=2,
        label="Outside breast"
    )

    ax.legend(
        loc="upper right",
        fontsize=8
    )

    plt.tight_layout()


    # ========================================================
    # SAVE ONLY TO VISUALIZATION FOLDER
    # ========================================================
    visualization_path = (
        VISUALIZATION_DIR
        / f"out_{image_number}.png"
    ) 

    plt.savefig(
        visualization_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(
        fig
    )

    saved_visualizations += 1


    if (
        image_number % 100 == 0
        or image_number
        == len(image_files)
    ):

        print(
            f"Processed "
            f"{image_number}/"
            f"{len(image_files)} "
            f"training images"
        )


# ============================================================
# 21. SAVE POINT VALIDITY FOR EVERY IMAGE
# ============================================================

individual_point_df = pd.DataFrame(
    individual_point_records
)

individual_point_df.to_csv(
    OUTPUT_DIR
    / "point_validity_for_every_training_image.csv",
    index=False
)


# ============================================================
# 22. SAVE SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    {
        "parameter": [
            "number_of_training_masks",
            "image_width",
            "image_height",
            "occupancy_threshold",
            "common_region_pixels",
            "safe_trapezoid_pixels",
            "number_of_selected_points",
            "mean_centroid_x",
            "mean_centroid_y",
            "median_centroid_x",
            "median_centroid_y",
            "std_centroid_x",
            "std_centroid_y",
            "normalized_mean_x",
            "normalized_mean_y"
        ],

        "value": [
            len(all_masks),
            IMAGE_SIZE,
            IMAGE_SIZE,
            OCCUPANCY_THRESHOLD,
            common_pixel_count,
            safe_pixel_count,
            NUMBER_OF_POINTS,
            mean_centroid[0],
            mean_centroid[1],
            median_centroid[0],
            median_centroid[1],
            std_centroid[0],
            std_centroid[1],
            mean_x_normalized,
            mean_y_normalized
        ]
    }
)

summary_df.to_csv(
    OUTPUT_DIR
    / "breast_location_summary.csv",
    index=False
)


# ============================================================
# 23. FINISHED
# ============================================================

print(
    "\n=========================================="
)

print(
    "ANALYSIS COMPLETED"
)

print(
    "=========================================="
)

print(
    "\nOriginal training images modified: NO"
)

print(
    "\nOriginal training image folder:"
)

print(
    IMAGE_DIR
)

print(
    "\nSeparate visualization folder:"
)

print(
    VISUALIZATION_DIR
)

print(
    "\nVisualizations saved:",
    saved_visualizations
)

print(
    "Visualizations skipped:",
    skipped_visualizations
)

print(
    "\nSelected points CSV:"
)

print(
    OUTPUT_DIR
    / "10_matlab_starting_points.csv"
)

print(
    "\nImage-by-image validity CSV:"
)

print(
    OUTPUT_DIR
    / "point_validity_for_every_training_image.csv"
)

print(
    "\nOverall selected-point figure:"
)

print(
    OUTPUT_DIR
    / "10_selected_starting_points.png"
)


# # Validation of Training-Derived Tumor Starting Points on Test Images 192x192 and 256x256

# In[26]:


from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# BASE DIRECTORY
# ============================================================

BASE_DIR = Path(
    r"D:\VIT model fusion\updated_simu"
)


# ============================================================
# CONFIGURATION FOR BOTH RESOLUTIONS
#
# IMPORTANT:
# 192 uses its OWN training-derived points.
# 256 uses its OWN training-derived points.
# No coordinate scaling is performed.
# ============================================================

CONFIGS = {

    "192x192": {

        "image_size": 192,

        "points_csv": (
            BASE_DIR
            / "train"
            / "Training_data"
            / "breast_location_analysis_192x192"
            / "10_matlab_starting_points.csv"
        ),

        "test_image_dir": (
            BASE_DIR
            / "test"
            / "Testing_data"
            / "192x192_images"
        ),

        "test_mask_dir": (
            BASE_DIR
            / "test"
            / "Testing_data"
            / "192x192_masks"
        ),
    },


    "256x256": {

        "image_size": 256,


        "points_csv": (
            BASE_DIR
            / "train"
            / "Training_data"
            / "breast_location_analysis_256x256"
            / "10_matlab_starting_points.csv"
        ),

        "test_image_dir": (
            BASE_DIR
            / "test"
            / "Testing_data"
            / "256x256_images"
        ),

        "test_mask_dir": (
            BASE_DIR
            / "test"
            / "Testing_data"
            / "256x256_masks"
        ),
    },
}


# ============================================================
# COMMON OUTPUT ROOT
# ============================================================

OUTPUT_ROOT = (
    BASE_DIR
    / "test"
    / "Testing_data"
    / "breast_location_analysis"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# VALID IMAGE EXTENSIONS
# ============================================================

VALID_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
)


# ============================================================
# PROCESS EACH RESOLUTION
# ============================================================

for resolution, config in CONFIGS.items():

    print("\n==========================================")
    print(f"PROCESSING {resolution}")
    print("==========================================")


    # --------------------------------------------------------
    # SETTINGS FOR THIS RESOLUTION
    # --------------------------------------------------------

    IMAGE_SIZE = config["image_size"]

    POINTS_CSV = config["points_csv"]

    TEST_IMAGE_DIR = config["test_image_dir"]

    TEST_MASK_DIR = config["test_mask_dir"]


    # --------------------------------------------------------
    # SEPARATE OUTPUT FOR THIS RESOLUTION
    # --------------------------------------------------------

    RESOLUTION_OUTPUT_DIR = (
        OUTPUT_ROOT
        / resolution
    )

    VISUALIZATION_DIR = (
        RESOLUTION_OUTPUT_DIR
        / "visualization"
    )

    RESOLUTION_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    VISUALIZATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # ========================================================
    # 1. CHECK PATHS
    # ========================================================

    if not POINTS_CSV.exists():

        raise FileNotFoundError(
            f"\n{resolution} point CSV not found:\n"
            f"{POINTS_CSV}"
        )


    if not TEST_IMAGE_DIR.exists():

        raise FileNotFoundError(
            f"\n{resolution} test image folder not found:\n"
            f"{TEST_IMAGE_DIR}"
        )


    if not TEST_MASK_DIR.exists():

        raise FileNotFoundError(
            f"\n{resolution} test mask folder not found:\n"
            f"{TEST_MASK_DIR}"
        )


    # ========================================================
    # 2. LOAD THIS RESOLUTION'S TRAINING-DERIVED POINTS
    # ========================================================

    points_df = pd.read_csv(
        POINTS_CSV
    )


    required_columns = {
        "point",
        "x_python",
        "y_python"
    }


    if not required_columns.issubset(
        points_df.columns
    ):

        raise ValueError(
            f"{resolution} point CSV must contain "
            f"'point', 'x_python', and 'y_python'."
        )


    points_df = points_df.copy()


    selected_points = (
        points_df[
            [
                "x_python",
                "y_python"
            ]
        ]
        .to_numpy(
            dtype=np.int32
        )
    )


    point_names = (
        points_df["point"]
        .astype(str)
        .tolist()
    )


    print(
        f"\n{resolution} training-derived points:"
    )


    for name, (x, y) in zip(
        point_names,
        selected_points
    ):

        print(
            f"{name}: "
            f"Python (X={x}, Y={y}) | "
            f"MATLAB (X={x+1}, Y={y+1})"
        )


    # ========================================================
    # 3. LOAD TEST IMAGES
    # ========================================================

    test_image_files = sorted([

        path

        for path in TEST_IMAGE_DIR.iterdir()

        if (
            path.is_file()
            and
            path.suffix.lower()
            in VALID_EXTENSIONS
        )

    ])


    print(
        f"\n{resolution} test images found:",
        len(test_image_files)
    )


    if len(test_image_files) == 0:

        raise RuntimeError(
            f"No {resolution} test images found."
        )


    # ========================================================
    # 4. VISUALIZE POINTS
    # ========================================================

    saved_visualizations = 0
    skipped_visualizations = 0

    individual_records = []


    for image_number, image_path in enumerate(
        test_image_files,
        start=1
    ):

        # ----------------------------------------------------
        # READ IMAGE
        # ----------------------------------------------------

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )


        if image is None:

            print(
                "Skipped unreadable image:",
                image_path.name
            )

            skipped_visualizations += 1

            continue


        if image.shape != (
            IMAGE_SIZE,
            IMAGE_SIZE
        ):

            print(
                f"Skipped {image_path.name}: "
                f"shape = {image.shape}, "
                f"expected = "
                f"({IMAGE_SIZE}, {IMAGE_SIZE})"
            )

            skipped_visualizations += 1

            continue


        # ----------------------------------------------------
        # MATCH MASK
        # ----------------------------------------------------

        mask_path = (
            TEST_MASK_DIR
            / image_path.name
        )


        if not mask_path.exists():

            print(
                "Missing mask:",
                image_path.name
            )

            skipped_visualizations += 1

            continue


        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )


        if mask is None:

            print(
                "Unreadable mask:",
                mask_path.name
            )

            skipped_visualizations += 1

            continue


        if mask.shape != (
            IMAGE_SIZE,
            IMAGE_SIZE
        ):

            print(
                f"Skipped mask {mask_path.name}: "
                f"shape = {mask.shape}"
            )

            skipped_visualizations += 1

            continue


        binary_mask = (
            mask > 0
        )


        # ====================================================
        # CREATE VISUALIZATION
        # ====================================================

        fig, ax = plt.subplots(
            figsize=(7, 7)
        )


        ax.imshow(
            image,
            cmap="gray",
            origin="upper"
        )


        inside_count = 0


        # ====================================================
        # PLOT THIS RESOLUTION'S OWN POINTS
        # ====================================================

        for point_name, (x, y) in zip(
            point_names,
            selected_points
        ):

            # -----------------------------------------------
            # CHECK IMAGE BOUNDARY
            # -----------------------------------------------

            if not (
                0 <= x < IMAGE_SIZE
                and
                0 <= y < IMAGE_SIZE
            ):

                inside_breast = False

            else:

                inside_breast = bool(
                    binary_mask[
                        y,
                        x
                    ]
                )


            # -----------------------------------------------
            # GREEN = INSIDE
            # RED = OUTSIDE
            # -----------------------------------------------

            if inside_breast:

                point_color = "lime"

                inside_count += 1

            else:

                point_color = "red"


            # -----------------------------------------------
            # DRAW POINT
            # -----------------------------------------------

            ax.scatter(
                x,
                y,
                s=70,
                marker="o",
                facecolors="none",
                edgecolors=point_color,
                linewidths=2
            )


            # -----------------------------------------------
            # LABEL POINT
            # -----------------------------------------------

            ax.annotate(
                point_name,
                (x, y),
                xytext=(4, -5),
                textcoords="offset points",
                fontsize=8,
                color=point_color,
                fontweight="bold"
            )


            # -----------------------------------------------
            # SAVE VALIDITY RECORD
            # -----------------------------------------------

            individual_records.append({

                "resolution":
                    resolution,

                "image":
                    image_path.name,

                "point":
                    point_name,

                "x_python":
                    int(x),

                "y_python":
                    int(y),

                "x_matlab":
                    int(x + 1),

                "y_matlab":
                    int(y + 1),

                "inside_test_breast":
                    inside_breast
            })


        # ====================================================
        # FORMAT FIGURE
        # ====================================================

        ax.set_xlim(
            0,
            IMAGE_SIZE - 1
        )

        ax.set_ylim(
            IMAGE_SIZE - 1,
            0
        )


        ax.set_xlabel(
            "X coordinate"
        )

        ax.set_ylabel(
            "Y coordinate"
        )


        ax.set_title(
            f"{resolution} - {image_path.name}\n"
            f"{inside_count}/"
            f"{len(selected_points)} "
            f"training-derived points "
            f"inside test breast"
        )


        # ----------------------------------------------------
        # LEGEND
        # ----------------------------------------------------

        ax.scatter(
            [],
            [],
            facecolors="none",
            edgecolors="lime",
            s=70,
            linewidths=2,
            label="Inside test breast"
        )


        ax.scatter(
            [],
            [],
            facecolors="none",
            edgecolors="red",
            s=70,
            linewidths=2,
            label="Outside test breast"
        )


        ax.legend(
            loc="upper right",
            fontsize=8
        )


        plt.tight_layout()


        # ====================================================
        # SAVE SEPARATE VISUALIZATION
        # ====================================================

        output_path = (
            VISUALIZATION_DIR
            / image_path.name
        )


        plt.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight"
        )


        plt.close(
            fig
        )


        saved_visualizations += 1


        if (
            image_number % 100 == 0
            or
            image_number
            == len(test_image_files)
        ):

            print(
                f"{resolution}: processed "
                f"{image_number}/"
                f"{len(test_image_files)}"
            )


    # ========================================================
    # 5. SAVE DETAILED VALIDITY
    # ========================================================

    validity_df = pd.DataFrame(
        individual_records
    )


    VALIDITY_CSV_PATH = (
        RESOLUTION_OUTPUT_DIR
        / f"frozen_training_points_test_validity_{resolution}.csv"
    )


    validity_df.to_csv(
        VALIDITY_CSV_PATH,
        index=False
    )


    # ========================================================
    # 6. CREATE POINT SUMMARY
    # ========================================================

    point_summary = (
        validity_df
        .groupby(
            [
                "point",
                "x_python",
                "y_python",
                "x_matlab",
                "y_matlab"
            ]
        )
        ["inside_test_breast"]
        .agg(
            [
                "count",
                "sum",
                "mean"
            ]
        )
        .reset_index()
    )


    point_summary = point_summary.rename(
        columns={

            "count":
                "number_of_test_images",

            "sum":
                "number_of_test_breasts_containing_point",

            "mean":
                "fraction_of_test_breasts_containing_point"
        }
    )


    point_summary[
        "percentage_of_test_breasts_containing_point"
    ] = (
        point_summary[
            "fraction_of_test_breasts_containing_point"
        ]
        * 100.0
    )


    SUMMARY_CSV_PATH = (
        RESOLUTION_OUTPUT_DIR
        / f"frozen_training_points_test_summary_{resolution}.csv"
    )


    point_summary.to_csv(
        SUMMARY_CSV_PATH,
        index=False
    )


    # ========================================================
    # 7. PRINT SUMMARY
    # ========================================================

    print(
        f"\n{resolution} TEST GENERALIZATION RESULTS"
    )


    print(
        point_summary[
            [
                "point",
                "x_python",
                "y_python",
                "number_of_test_breasts_containing_point",
                "percentage_of_test_breasts_containing_point"
            ]
        ].to_string(
            index=False
        )
    )


    print(
        f"\n{resolution} visualizations saved:",
        saved_visualizations
    )


    print(
        "Skipped:",
        skipped_visualizations
    )


    print(
        "\nVisualization folder:"
    )

    print(
        VISUALIZATION_DIR
    )


    print(
        "\nValidity CSV:"
    )

    print(
        VALIDITY_CSV_PATH
    )


    print(
        "\nSummary CSV:"
    )

    print(
        SUMMARY_CSV_PATH
    )


# ============================================================
# FINISHED
# ============================================================

print(
    "\n=========================================="
)

print(
    "192x192 AND 256x256 VISUALIZATION COMPLETE"
)

print(
    "=========================================="
)

print(
    "\nPoints scaled between resolutions: NO"
)

print(
    "Each resolution used its own training-derived points: YES"
)

print(
    "KMeans rerun on test dataset: NO"
)

print(
    "Test images modified: NO"
)


# In[ ]:




