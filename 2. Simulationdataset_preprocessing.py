#!/usr/bin/env python
# coding: utf-8

# # scan all .dat files and find the nan and distribution of the datset

# In[1]:


import os
import numpy as np

SIM_ROOT = r"D:\VIT model fusion\updated_simu\simulation_train\res_train_data"

file_mins = []
file_maxs = []

invalid_nonfinite = 0
unreadable = 0

for root, _, files in os.walk(SIM_ROOT):
    for file in files:
        if not file.lower().endswith(".dat"):
            continue

        path = os.path.join(root, file)

        try:
            data = np.loadtxt(path, dtype=np.float64)

            if data.ndim != 2 or data.shape[1] < 3:
                unreadable += 1
                continue

            values = data[:, 2]

            if not np.isfinite(values).all():
                invalid_nonfinite += 1
                continue

            file_mins.append(float(values.min()))
            file_maxs.append(float(values.max()))

        except Exception:
            unreadable += 1

file_mins = np.array(file_mins)
file_maxs = np.array(file_maxs)

print("Finite files:", len(file_maxs))
print("Files with NaN/Inf:", invalid_nonfinite)
print("Unreadable files:", unreadable)

print("\nMinimum-value distribution")
for p in [0, 0.1, 1, 5, 50, 95, 99, 99.9, 100]:
    print(f"{p:5.1f} percentile: {np.percentile(file_mins, p):.8f}")

print("\nMaximum-value distribution")
for p in [0, 50, 90, 95, 99, 99.5, 99.9, 100]:
    print(f"{p:5.1f} percentile: {np.percentile(file_maxs, p):.8f}")


# In[4]:


print("\nUpper-tail maximum distribution")

for p in [
    95,
    96,
    97,
    97.5,
    98,
    98.5,
    98.8,
    99
]:
    print(
        f"{p:5.1f} percentile: "
        f"{np.percentile(file_maxs, p):.10e}"
    )

print("\nFiles above possible thresholds")

for threshold in [1.5,1.6, 2.0, 2.5, 3.0, 5.0, 10.0, 100.0]:
    print(
        f"> {threshold}: "
        f"{np.sum(file_maxs > threshold)}"
    )


# In[6]:


print("\nLower-tail minimum distribution")

for p in [
    0,
    0.5,
    1,
    1.5,
    2,
    2.5,
    3,
    4,
    5
]:
    print(
        f"{p:5.1f} percentile: "
        f"{np.percentile(file_mins, p):.10e}"
    )

print("\nFiles below possible thresholds")

for threshold in [-0.05, -0.07,-0.09, -0.1, -0.2, -0.5, -1.0]:
    print(
        f"< {threshold}: "
        f"{np.sum(file_mins < threshold)}"
    )


# In[7]:


import os
import numpy as np
import matplotlib.pyplot as plt


SIM_ROOT = r"D:\VIT model fusion\updated_simu\simulation_train\res_train_data"

# Expected simulation grid
EXPECTED_SHAPE = (256, 256)
EXPECTED_POINTS = 256 * 256   

file_mins = []
file_maxs = []

invalid_nonfinite = 0
invalid_shape = 0
unreadable = 0
total_dat_files = 0

# Read simulation files

for root, _, files in os.walk(SIM_ROOT):

    for file in files:

        if not file.lower().endswith(".dat"):
            continue

        total_dat_files += 1

        filepath = os.path.join(root, file)

        try:
            data = np.loadtxt(filepath, dtype=np.float64)


            if data.ndim != 2 or data.shape[1] < 3:
                unreadable += 1
                continue


            if data.shape[0] != EXPECTED_POINTS:
                invalid_shape += 1
                continue

            x_values = np.unique(data[:, 0])
            y_values = np.unique(data[:, 1])

            if (
                len(x_values) != EXPECTED_SHAPE[1]
                or len(y_values) != EXPECTED_SHAPE[0]
            ):
                invalid_shape += 1
                continue

            # Tumor concentration
            values = data[:, 2]


            if not np.isfinite(values).all():
                invalid_nonfinite += 1
                continue

            file_mins.append(float(values.min()))
            file_maxs.append(float(values.max()))

        except Exception:
            unreadable += 1
            continue


file_mins = np.array(file_mins, dtype=np.float64)
file_maxs = np.array(file_maxs, dtype=np.float64)


# Final thresholds determined from distribution analysis

LOWER_LIMIT = -0.10
UPPER_LIMIT = 1.60


# Count discarded simulations

min_outliers = np.sum(file_mins < LOWER_LIMIT)
max_outliers = np.sum(file_maxs > UPPER_LIMIT)

# Files failing either threshold
threshold_outliers = np.sum(
    (file_mins < LOWER_LIMIT) |
    (file_maxs > UPPER_LIMIT)
)

# Files satisfying both thresholds
accepted_files = np.sum(
    (file_mins >= LOWER_LIMIT) &
    (file_maxs <= UPPER_LIMIT)
)


# Print summary

print("\n==============================================")
print("SIMULATION CONCENTRATION ANALYSIS")
print("==============================================")

print(f"Total .dat files found       : {total_dat_files}")
print(f"Finite valid-shape files     : {len(file_mins)}")
print(f"Files with NaN/Inf           : {invalid_nonfinite}")
print(f"Files with incorrect shape   : {invalid_shape}")
print(f"Unreadable/invalid files     : {unreadable}")

print("\nThresholds")
print(f"Lower threshold              : {LOWER_LIMIT}")
print(f"Upper threshold              : {UPPER_LIMIT}")

print("\nThreshold analysis")
print(f"Minimum below -0.10          : {min_outliers}")
print(f"Maximum above 1.60           : {max_outliers}")
print(f"Failing either threshold     : {threshold_outliers}")
print(f"Accepted simulations         : {accepted_files}")


# Keep accepted-range values only for visualization

# Minimum-value distribution
plot_mins = file_mins[
    (file_mins >= LOWER_LIMIT) &
    (file_mins <= 0.05)
]

# Maximum-value distribution
plot_maxs = file_maxs[
    (file_maxs >= 0.0) &
    (file_maxs <= UPPER_LIMIT)
]


# Create figure

fig, axes = plt.subplots(1, 2, figsize=(13, 5))


# (a) Minimum values

axes[0].hist(
    plot_mins,
    bins=30,
    edgecolor="black"
)

axes[0].axvline(
    LOWER_LIMIT,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Lower threshold ({LOWER_LIMIT:.2f})\n"
          f"Below threshold: {min_outliers}"
)

axes[0].set_xlim(-0.11, 0.05)

axes[0].set_xlabel("Minimum tumor concentration")
axes[0].set_ylabel("Number of simulation files")
axes[0].set_title("(a) Minimum values")

axes[0].grid(alpha=0.3)

axes[0].legend(
    loc="upper left",
    frameon=True,
    fancybox=False,
    edgecolor="black"
)


# (b) Maximum values

axes[1].hist(
    plot_maxs,
    bins=30,
    edgecolor="black"
)

axes[1].axvline(
    UPPER_LIMIT,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Upper threshold ({UPPER_LIMIT:.2f})\n"
          f"Above threshold: {max_outliers}"
)

axes[1].set_xlim(0, 1.65)

axes[1].set_xlabel("Maximum tumor concentration")
axes[1].set_ylabel("Number of simulation files")
axes[1].set_title("(b) Maximum values")

axes[1].grid(alpha=0.3)

axes[1].legend(
    loc="upper left",
    frameon=True,
    fancybox=False,
    edgecolor="black"
)


# Save figure

plt.tight_layout()

plt.savefig(
    r"C:\Users\Sobia\Desktop\Simulation paper\Tumor_train_Concentration_Distribution_256.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# In[8]:


import os
import re
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


# PATHS


# New 256 × 256 simulation data
SIM_ROOT = r"D:\VIT model fusion\updated_simu\simulation_train\res_train_data"

# folder containing initial 256 × 256 images
IMG_ROOT = r"D:\VIT model fusion\updated_simu\train\Training_data\256x256_images"

# Folder containing CSV files used for case -> patient mapping
CSV_FOLDER = r"D:\VIT model fusion\updated_simu\train\Training_data\case_to_patient_mapping_256.csv"

# Output folder
SAVE_ROOT = r"D:\VIT model fusion\updated_simu\Clean_traindataset"

os.makedirs(SAVE_ROOT, exist_ok=True)


# DATA SETTINGS


IMG_EXT = ".png"

RHO_VALUE = 0.025

# New image / simulation size
EXPECTED_SHAPE = (256, 256)


# CLEANING THRESHOLDS


MIN_ALLOWED = -0.10
MAX_ALLOWED = 1.60

# Extra protection against catastrophic numerical explosion
MAX_ABS_ALLOWED = 1e6

REMOVE_IMAGES = []

# CASE -> PATIENT ID MAPPING


mapping_df = pd.read_csv(CSV_FOLDER)

print("\nPatient mapping CSV loaded")
print("Columns:", mapping_df.columns.tolist())
print("Number of rows:", len(mapping_df))


# In[9]:


# BUILD CASE -> PATIENT DICTIONARY


# Make sure case_id is integer
mapping_df["case_id"] = mapping_df["case_id"].astype(int)

# Keep patient IDs as strings
mapping_df["patient_id"] = mapping_df["patient_id"].astype(str)

case_to_patient = dict(
    zip(
        mapping_df["case_id"],
        mapping_df["patient_id"]
    )
)

print("\nCase-to-patient mapping created")
print("Mapped cases:", len(case_to_patient))
print("Unique patients:", mapping_df["patient_id"].nunique())

print("\nFirst 10 mappings:")
for case_id, patient_id in list(case_to_patient.items())[:10]:
    print(case_id, "->", patient_id)


# In[17]:


# INITIALIZE STORAGE LISTS

X_img_list = []
X_params_list = []
Y_list = []

case_id_list = []
patient_id_list = []

skipped = []
correction_log = []
removed_log = []

print("Storage lists initialized.")


# In[18]:


print(len(X_img_list))
print(len(Y_list))
print(len(case_id_list))


# In[11]:


import os
import re
import numpy as np
from PIL import Image


def extract_step_number(filename):
    """
    Extract solution number from filenames such as:
    solution_00.dat
    solution_01.dat
    solution_10.dat
    """
    match = re.search(r"solution_(\d+)", filename, re.IGNORECASE)

    if match:
        return int(match.group(1))

    return None


def step_to_time(step):
    """
    Simulation time mapping:

    solution_00 -> 100 days
    solution_01 -> 190 days
    solution_02 -> 280 days
    ...

    Time increment = 90 days
    """
    return 100 + (step * 90)


def extract_initial_location(folder_name):
    """
    Extract x and y coordinates from simulation folder names.

    Example:
    sim_x35y80 -> x = 35, y = 80
    """
    match = re.search(
        r"sim_x(-?\d+)y(-?\d+)",
        folder_name,
        re.IGNORECASE
    )

    if match:
        x_init = int(match.group(1))
        y_init = int(match.group(2))

        return x_init, y_init

    return None, None


print("Helper functions created successfully.")


# In[12]:


import re

# Add all correction files here
CORRECTION_FILES = [
    r"D:\VIT model fusion\updated_simu\Simulation_traindescription\train_dataset_description\corrected_sims_v0.txt",
    r"D:\VIT model fusion\updated_simu\Simulation_traindescription\train_dataset_description\corrected_sims_v1.txt",
    r"D:\VIT model fusion\updated_simu\Simulation_traindescription\train_dataset_description\corrected_sims_v2.txt",
]


def read_corrections(file_path):
    corrections = {}

    pattern = re.compile(
        r"Simulation of image\s+(\d+)"
        r"\s+at location x=([-\d.]+),\s*y=([-\d.]+)"
        r"\s+corrected successfully\s+\(was y=([-\d.]+)\)",
        re.IGNORECASE
    )

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:

            match = pattern.search(line)

            if match:
                case_id = int(match.group(1))
                x = int(float(match.group(2)))
                new_y = int(float(match.group(3)))
                old_y = int(float(match.group(4)))

                key = (case_id, x, old_y)
                value = (x, new_y)

                corrections[key] = value

    return corrections


# ---------------------------------------------
# COMBINE ALL CORRECTION FILES
# ---------------------------------------------

CORRECTIONS = {}
conflicts = []

for file_path in CORRECTION_FILES:

    current_corrections = read_corrections(file_path)

    print(
        file_path,
        "->",
        len(current_corrections),
        "corrections"
    )

    for key, value in current_corrections.items():

        # Same correction key already exists
        if key in CORRECTIONS:

            # Different corrected value = conflict
            if CORRECTIONS[key] != value:
                conflicts.append(
                    (
                        key,
                        CORRECTIONS[key],
                        value,
                        file_path
                    )
                )

        else:
            CORRECTIONS[key] = value


print("\nTotal combined corrections:", len(CORRECTIONS))
print("Number of conflicts:", len(conflicts))


if conflicts:
    print("\nConflicts found:")

    for conflict in conflicts:
        print(conflict)

else:
    print("No conflicting corrections found.")


print("\nFirst 10 combined corrections:")

for key, value in list(CORRECTIONS.items())[:10]:
    print(key, "->", value)


# In[19]:


# PREPARE OLD AND NEW CORRECTED LOCATION LOOKUPS

OLD_CORRECTED_LOCATIONS = {}
NEW_CORRECTED_LOCATIONS = {}

for (case_id, old_x, old_y), (new_x, new_y) in CORRECTIONS.items():

    # Skip entries where location did not actually change
    if (old_x, old_y) == (new_x, new_y):
        continue

    OLD_CORRECTED_LOCATIONS.setdefault(case_id, set()).add(
        (old_x, old_y)
    )

    NEW_CORRECTED_LOCATIONS.setdefault(case_id, set()).add(
        (new_x, new_y)
    )

print("Cases with actual corrections:", len(OLD_CORRECTED_LOCATIONS))

print(
    "Old locations to exclude:",
    sum(len(v) for v in OLD_CORRECTED_LOCATIONS.values())
)

print(
    "New corrected locations to accept:",
    sum(len(v) for v in NEW_CORRECTED_LOCATIONS.values())
)


# In[13]:


# ORIGINAL VALID SIMULATION LOCATIONS

VALID_LOCATIONS = {
    (20,110),
    (20,125),
    (20,135),
    (25,140),
    (25,115),
    (30,120),
    (30,150),
    (35,105),
    (35,145),
    (40,125),
}

print("Number of valid locations:", len(VALID_LOCATIONS))
print(sorted(VALID_LOCATIONS))


# In[14]:


# READ INITIAL IMAGE

def read_initial_image(image_path):
    try:
        img = Image.open(image_path).convert("L")
        img = np.array(img, dtype=np.float32)

        if img.shape != EXPECTED_SHAPE:
            return None, f"Wrong image shape: {img.shape}"

        img = img / 255.0

        return img, None

    except Exception as e:
        return None, str(e)



# READ SIMULATION .DAT FILE


def read_dat_as_image(dat_path):
    try:
        data = np.loadtxt(dat_path)

    except Exception as e:
        return None, f"Could not read file: {e}"

    # Must have 3 columns: x, y, concentration
    if data.ndim != 2 or data.shape[1] != 3:
        return None, f"Expected 3 columns, found shape {data.shape}"

    x = data[:, 0]
    y = data[:, 1]
    concentration = data[:, 2]

    # Reject NaN / Inf
    if not np.all(np.isfinite(concentration)):
        return None, "NaN or Inf found"

    # Reject catastrophic numerical explosion
    if np.max(np.abs(concentration)) > MAX_ABS_ALLOWED:
        return None, "Extreme numerical values found"

    unique_x = np.unique(x)
    unique_y = np.unique(y)

    if len(unique_x) != EXPECTED_SHAPE[1]:
        return None, f"Expected 256 unique x values, found {len(unique_x)}"

    if len(unique_y) != EXPECTED_SHAPE[0]:
        return None, f"Expected 256 unique y values, found {len(unique_y)}"

    # Sort by y and then x
    order = np.lexsort((x, y))
    concentration = concentration[order]

    target = concentration.reshape(EXPECTED_SHAPE)

    return target.astype(np.float32), None


print("Image and DAT reading functions created successfully.")


# In[20]:


# ============================================================
# CLEANING LOOP WITH CORRECTED LOCATION HANDLING
# ============================================================

processed_cases = 0
valid_samples = 0
removed_samples = 0
corrected_locations = 0

for case_folder in sorted(
    os.listdir(SIM_ROOT),
    key=lambda x: int(x) if x.isdigit() else 999999
):
    if not case_folder.isdigit():
        continue

    case_id = int(case_folder)
    case_path = os.path.join(SIM_ROOT, case_folder)

    if not os.path.isdir(case_path):
        continue

    processed_cases += 1

    # --------------------------------------------------------
    # PATIENT ID
    # --------------------------------------------------------
    patient_id = case_to_patient.get(case_id)

    if patient_id is None:
        skipped.append({
            "case_id": case_id,
            "reason": "Patient ID not found"
        })
        continue

    # --------------------------------------------------------
    # INITIAL IMAGE
    # --------------------------------------------------------
    image_filename = f"out_{case_id}.png"
    image_path = os.path.join(IMG_ROOT, image_filename)

    if not os.path.exists(image_path):
        skipped.append({
            "case_id": case_id,
            "reason": f"Initial image not found: {image_filename}"
        })
        continue

    init_img, img_error = read_initial_image(image_path)

    if img_error is not None:
        skipped.append({
            "case_id": case_id,
            "reason": img_error
        })
        continue

    # --------------------------------------------------------
    # SIMULATION FOLDERS
    # --------------------------------------------------------
    for sim_folder in os.listdir(case_path):

        sim_path = os.path.join(case_path, sim_folder)

        if not os.path.isdir(sim_path):
            continue

        x_init, y_init = extract_initial_location(sim_folder)

        if x_init is None or y_init is None:
            continue

        current_location = (x_init, y_init)

        # ====================================================
        # LOCATION SELECTION
        # ====================================================

        # Case has actual corrections
        if case_id in OLD_CORRECTED_LOCATIONS:

            # Skip old incorrect location
            if current_location in OLD_CORRECTED_LOCATIONS[case_id]:
                skipped.append({
                    "case_id": case_id,
                    "simulation_folder": sim_folder,
                    "reason": f"Old corrected location excluded {current_location}"
                })
                continue

            # Accept corrected location
            elif current_location in NEW_CORRECTED_LOCATIONS[case_id]:

                correction_log.append({
                    "case_id": case_id,
                    "location": current_location
                })

                corrected_locations += 1

            # Otherwise allow original valid locations
            elif current_location not in VALID_LOCATIONS:

                skipped.append({
                    "case_id": case_id,
                    "simulation_folder": sim_folder,
                    "reason": f"Invalid location {current_location}"
                })
                continue

        # Case has no actual correction
        else:

            if current_location not in VALID_LOCATIONS:

                skipped.append({
                    "case_id": case_id,
                    "simulation_folder": sim_folder,
                    "reason": f"Invalid location {current_location}"
                })
                continue

        # --------------------------------------------------------
        # DAT FILES
        # --------------------------------------------------------
        dat_files = [
            f for f in os.listdir(sim_path)
            if f.lower().endswith(".dat")
            and extract_step_number(f) is not None
        ]

        dat_files.sort(
            key=lambda f: extract_step_number(f)
        )

        for dat_file in dat_files:

            step = extract_step_number(dat_file)

            time_days = step_to_time(step)

            dat_path = os.path.join(
                sim_path,
                dat_file
            )

            target, dat_error = read_dat_as_image(dat_path)

            # ----------------------------------------------------
            # INVALID DAT FILE
            # ----------------------------------------------------
            if dat_error is not None:

                removed_samples += 1

                removed_log.append({
                    "case_id": case_id,
                    "patient_id": patient_id,
                    "location": current_location,
                    "file": dat_file,
                    "reason": dat_error
                })

                continue

            # ----------------------------------------------------
            # RANGE CHECK
            # ----------------------------------------------------
            target_min = float(np.min(target))
            target_max = float(np.max(target))

            if (
                target_min < MIN_ALLOWED
                or
                target_max > MAX_ALLOWED
            ):

                removed_samples += 1

                removed_log.append({
                    "case_id": case_id,
                    "patient_id": patient_id,
                    "location": current_location,
                    "file": dat_file,
                    "min": target_min,
                    "max": target_max,
                    "reason": "Outside allowed concentration range"
                })

                continue

            # ----------------------------------------------------
            # CLIP SMALL NEGATIVE VALUES
            # ----------------------------------------------------
            target = np.clip(
                target,
                0.0,
                None
            )

            # ----------------------------------------------------
            # STORE VALID SAMPLE
            # ----------------------------------------------------
            X_img_list.append(
                init_img.astype(np.float32)
            )

            X_params_list.append([
                float(x_init),
                float(y_init),
                float(RHO_VALUE),
                float(time_days)
            ])

            Y_list.append(
                target.astype(np.float32)
            )

            case_id_list.append(
                case_id
            )

            patient_id_list.append(
                patient_id
            )

            valid_samples += 1


# ============================================================
# SUMMARY
# ============================================================

print("\n======================================")
print("CLEANING LOOP COMPLETED")
print("======================================")

print("Processed cases:", processed_cases)
print("Valid samples:", valid_samples)
print("Removed simulation samples:", removed_samples)
print("Corrected locations used:", corrected_locations)
print("Skipped entries:", len(skipped))

print("\nStored list lengths:")
print("X_img_list:", len(X_img_list))
print("X_params_list:", len(X_params_list))
print("Y_list:", len(Y_list))
print("case_id_list:", len(case_id_list))
print("patient_id_list:", len(patient_id_list))


# In[21]:


from collections import Counter

# ============================================================
# CHECK CLEANING RESULTS BEFORE SAVING
# ============================================================

print("======================================")
print("SKIPPED REASONS")
print("======================================")

skip_reasons = Counter(
    item["reason"] for item in skipped
)

for reason, count in skip_reasons.most_common():
    print(count, "->", reason)


print("\n======================================")
print("REMOVED SAMPLE REASONS")
print("======================================")

removed_reasons = Counter(
    item["reason"] for item in removed_log
)

for reason, count in removed_reasons.most_common():
    print(count, "->", reason)


print("\n======================================")
print("CORRECTIONS")
print("======================================")

print("Corrections available in dictionary:", len(CORRECTIONS))
print("Corrections actually applied:", len(correction_log))


print("\nFirst 10 applied corrections:")

for item in correction_log[:10]:
    print(item)


print("\n======================================")
print("FINAL LOCATIONS USED")
print("======================================")

final_locations = Counter(
    (int(p[0]), int(p[1]))
    for p in X_params_list
)

for location, count in sorted(final_locations.items()):
    print(location, "->", count, "samples")


print("\n======================================")
print("TIME VALUES USED")
print("======================================")

times = sorted(
    set(int(p[3]) for p in X_params_list)
)

print(times)


print("\n======================================")
print("PATIENT CHECK")
print("======================================")

print(
    "Unique patients in cleaned dataset:",
    len(set(patient_id_list))
)

print(
    "Unique cases in cleaned dataset:",
    len(set(case_id_list))
)


# In[26]:


# ============================================================
# CONVERT LISTS TO NUMPY ARRAYS
# ============================================================

X_img = np.array(X_img_list, dtype=np.float32)
X_params = np.array(X_params_list, dtype=np.float32)
Y = np.array(Y_list, dtype=np.float32)

case_ids = np.array(case_id_list, dtype=np.int32)
patient_ids = np.array(patient_id_list, dtype=str)

print("X_img shape:", X_img.shape)
print("X_params shape:", X_params.shape)
print("Y shape:", Y.shape)
print("case_ids shape:", case_ids.shape)
print("patient_ids shape:", patient_ids.shape)

print("\nDtypes:")
print("X_img:", X_img.dtype)
print("X_params:", X_params.dtype)
print("Y:", Y.dtype)
print("case_ids:", case_ids.dtype)
print("patient_ids:", patient_ids.dtype)


# In[27]:


# SAVE CLEANED DATASET

os.makedirs(SAVE_ROOT, exist_ok=True)

np.save(
    os.path.join(SAVE_ROOT, "X_img_train_cleaned.npy"),
    X_img
)

np.save(
    os.path.join(SAVE_ROOT, "X_params_train_cleaned.npy"),
    X_params
)

np.save(
    os.path.join(SAVE_ROOT, "Y_train_cleaned.npy"),
    Y
)

np.save(
    os.path.join(SAVE_ROOT, "case_ids_train_cleaned.npy"),
    case_ids
)

np.save(
    os.path.join(SAVE_ROOT, "patient_ids_train_cleaned.npy"),
    patient_ids
)

print("Cleaned dataset saved successfully.")
print("Saved to:", SAVE_ROOT)


# In[28]:


# VERIFY SAVED FILES USING MEMORY MAPPING


X_img_check = np.load(
    os.path.join(SAVE_ROOT, "X_img_train_cleaned.npy"),
    mmap_mode="r"
)

X_params_check = np.load(
    os.path.join(SAVE_ROOT, "X_params_train_cleaned.npy"),
    mmap_mode="r"
)

Y_check = np.load(
    os.path.join(SAVE_ROOT, "Y_train_cleaned.npy"),
    mmap_mode="r"
)

case_ids_check = np.load(
    os.path.join(SAVE_ROOT, "case_ids_train_cleaned.npy"),
    mmap_mode="r"
)

patient_ids_check = np.load(
    os.path.join(SAVE_ROOT, "patient_ids_train_cleaned.npy"),
    mmap_mode="r"
)

print("X_img:", X_img_check.shape, X_img_check.dtype)
print("X_params:", X_params_check.shape, X_params_check.dtype)
print("Y:", Y_check.shape, Y_check.dtype)
print("case_ids:", case_ids_check.shape, case_ids_check.dtype)
print("patient_ids:", patient_ids_check.shape, patient_ids_check.dtype)


# In[29]:


from sklearn.model_selection import GroupShuffleSplit


# PATIENT-WISE TRAIN / VALIDATION SPLIT


gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.10,   # 10% validation
    random_state=42
)

train_idx, val_idx = next(
    gss.split(
        X_params_check,
        Y_check,
        groups=patient_ids_check
    )
)

print("Train samples:", len(train_idx))
print("Validation samples:", len(val_idx))


# In[30]:


train_patients = set(patient_ids_check[train_idx])
val_patients = set(patient_ids_check[val_idx])

overlap = train_patients.intersection(val_patients)

print("Train patients:", len(train_patients))
print("Validation patients:", len(val_patients))
print("Patient overlap:", overlap)


# In[31]:


# SAVE TRAIN / VALIDATION INDICES


np.save(
    os.path.join(SAVE_ROOT, "train_idx.npy"),
    train_idx
)

np.save(
    os.path.join(SAVE_ROOT, "val_idx.npy"),
    val_idx
)

print("Train/validation indices saved.")


# In[2]:


import os
import numpy as np

# Put your folder path here
DATA_DIR = r"D:\VIT model fusion\updated_simu\Clean_traindataset"

patient_ids = np.load(
    os.path.join(DATA_DIR, "patient_ids_train_cleaned.npy")
)

train_idx = np.load(
    os.path.join(DATA_DIR, "train_idx.npy")
)

val_idx = np.load(
    os.path.join(DATA_DIR, "val_idx.npy")
)

# Total unique patients
unique_patients = np.unique(patient_ids)

# Train / validation patients
train_patients = np.unique(patient_ids[train_idx])
val_patients = np.unique(patient_ids[val_idx])

print("Total samples:", len(patient_ids))
print("Total unique patients:", len(unique_patients))
print("Train unique patients:", len(train_patients))
print("Validation unique patients:", len(val_patients))

print(
    "Patient overlap:",
    len(np.intersect1d(train_patients, val_patients))
)


# In[3]:


import os
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = r"D:\VIT model fusion\updated_simu\Clean_traindataset"

X_img = np.load(
    os.path.join(DATA_DIR, "X_img_train_cleaned.npy"),
    mmap_mode="r"
)

X_params = np.load(
    os.path.join(DATA_DIR, "X_params_train_cleaned.npy"),
    mmap_mode="r"
)

train_idx = np.load(
    os.path.join(DATA_DIR, "train_idx.npy")
)

sample_idx = int(train_idx[0])

mammogram = np.asarray(
    X_img[sample_idx],
    dtype=np.float32
)

x, y, rho, t = X_params[sample_idx]

H, W = mammogram.shape

xi = int(round(float(x)))
yi = int(round(float(y)))

location_map = np.zeros(
    (H, W),
    dtype=np.float32
)

location_map[yi, xi] = 1.0

TIME_MIN = 100.0
TIME_MAX = 1000.0

time_norm = (
    (float(t) - TIME_MIN)
    /
    (TIME_MAX - TIME_MIN)
)

time_norm = np.clip(
    time_norm,
    0.0,
    1.0
)

time_map = np.full(
    (H, W),
    time_norm,
    dtype=np.float32
)

RHO_REFERENCE = 0.025

rho_norm = (
    float(rho)
    /
    RHO_REFERENCE
)

rho_map = np.full(
    (H, W),
    rho_norm,
    dtype=np.float32
)

four_channel_input = np.stack(
    [
        mammogram,
        location_map,
        time_map,
        rho_map
    ],
    axis=0
).astype(np.float32)

print("Sample index:", sample_idx)
print("Input shape:", four_channel_input.shape)
print("Starting X:", xi)
print("Starting Y:", yi)
print("Rho:", rho)
print("Time:", t)
print("Normalized time:", time_norm)
print("Normalized rho:", rho_norm)

fig, axes = plt.subplots(
    1,
    4,
    figsize=(16, 4.2)
)

axes[0].imshow(
    mammogram,
    cmap="gray",
    vmin=0,
    vmax=1
)

axes[0].set_title(
    "(a) Normalized Mammogram",
    fontsize=11
)

axes[0].axis("off")

im1 = axes[1].imshow(
    location_map,
    cmap="hot",
    vmin=0,
    vmax=1,
    interpolation="nearest"
)

axes[1].set_title(
    "(b) Tumor-Location Map",
    fontsize=11
)

zoom = 20

axes[1].set_xlim(
    max(0, xi - zoom),
    min(W, xi + zoom)
)

axes[1].set_ylim(
    min(H, yi + zoom),
    max(0, yi - zoom)
)

axes[1].axis("off")

plt.colorbar(
    im1,
    ax=axes[1],
    fraction=0.046,
    pad=0.04
)

im2 = axes[2].imshow(
    time_map,
    cmap="viridis",
    vmin=0,
    vmax=1
)

axes[2].set_title(
    f"(c) Normalized Time Map\n"
    f"t={int(t)} days, normalized={time_norm:.3f}",
    fontsize=11
)

axes[2].axis("off")

plt.colorbar(
    im2,
    ax=axes[2],
    fraction=0.046,
    pad=0.04
)

im3 = axes[3].imshow(
    rho_map,
    cmap="viridis",
    vmin=0,
    vmax=1
)

axes[3].set_title(
    f"(d) Normalized Proliferation-Rate Map\n"
    f"rho={rho:.4f}, normalized={rho_norm:.3f}",
    fontsize=11
)

axes[3].axis("off")

plt.colorbar(
    im3,
    ax=axes[3],
    fraction=0.046,
    pad=0.04
)

plt.tight_layout()

save_path = os.path.join(
    DATA_DIR,
    "attention_unet_four_input_channels.png"
)

plt.savefig(
    save_path,
    dpi=600,
    bbox_inches="tight"
)

plt.show()

print("Figure saved at:", save_path)


# # Test dataset settings

# In[1]:


import os
import re
import cv2
import numpy as np
import pandas as pd

from tqdm import tqdm



# TEST DATA PATHS

BASE_DIR = r"D:\VIT model fusion\updated_simu"

# MATLAB test simulations
SIM_ROOT = os.path.join(
    BASE_DIR,
    "simulation_test",
    "res_test_data"
)

# Preprocessed 256x256 test mammograms
IMG_ROOT = os.path.join(
    BASE_DIR,
    "test",
    "Testing_data",
    "256x256_images"
)

# Case ID -> Patient ID mapping
MAPPING_CSV = os.path.join(
    BASE_DIR,
    "test",
    "Testing_data",
    "case_to_patient_mapping_test.csv"
)

# Folder where final test .npy files will be saved
SAVE_ROOT = os.path.join(
    BASE_DIR,
    "Clean_testdataset"
)

os.makedirs(SAVE_ROOT, exist_ok=True)


# In[3]:


mapping_df = pd.read_csv(MAPPING_CSV)

print("Columns:")
print(mapping_df.columns.tolist())

print("\nFirst 5 rows:")
print(mapping_df.head())

print("\nTotal rows:", len(mapping_df))


# In[4]:


mapping_df["case_id"] = mapping_df["case_id"].astype(int)
mapping_df["patient_id"] = mapping_df["patient_id"].astype(str)

case_to_patient = dict(
    zip(
        mapping_df["case_id"],
        mapping_df["patient_id"]
    )
)

print("Mapped cases:", len(case_to_patient))
print("Unique patients:", mapping_df["patient_id"].nunique())


# In[5]:


# CHECK RAW TEST SIMULATION VALUE DISTRIBUTION


all_values = []

for case_folder in os.listdir(SIM_ROOT):

    case_path = os.path.join(
        SIM_ROOT,
        case_folder
    )

    if not os.path.isdir(case_path):
        continue

    for sim_folder in os.listdir(case_path):

        sim_path = os.path.join(
            case_path,
            sim_folder
        )

        if not os.path.isdir(sim_path):
            continue

        for filename in os.listdir(sim_path):

            if not filename.lower().endswith(".dat"):
                continue

            dat_path = os.path.join(
                sim_path,
                filename
            )

            try:
                data = np.loadtxt(dat_path)

                if data.ndim != 2 or data.shape[1] != 3:
                    continue

                concentration = data[:, 2]

                concentration = concentration[
                    np.isfinite(concentration)
                ]

                all_values.append(concentration)

            except:
                continue


all_values = np.concatenate(all_values)

print("Total concentration values:", len(all_values))

print("\nMinimum :", np.min(all_values))
print("Maximum :", np.max(all_values))

print("\nPercentiles:")

for p in [
    0.01,
    0.1,
    1,
    5,
    25,
    50,
    75,
    95,
    99,
    99.9,
    99.99
]:
    print(
        f"{p}% :",
        np.percentile(all_values, p)
    )


# In[6]:


# ============================================================
# PERCENTILES AFTER REMOVING NUMERICALLY EXPLODED FILES
# ============================================================

clean_values = []

total_files = 0
exploded_files = 0
valid_files = 0

MAX_ABS_ALLOWED = 1e6

for case_folder in os.listdir(SIM_ROOT):

    case_path = os.path.join(SIM_ROOT, case_folder)

    if not os.path.isdir(case_path):
        continue

    for sim_folder in os.listdir(case_path):

        sim_path = os.path.join(case_path, sim_folder)

        if not os.path.isdir(sim_path):
            continue

        for filename in os.listdir(sim_path):

            if not filename.lower().endswith(".dat"):
                continue

            total_files += 1

            dat_path = os.path.join(
                sim_path,
                filename
            )

            try:
                data = np.loadtxt(dat_path)

                if data.ndim != 2 or data.shape[1] != 3:
                    continue

                concentration = data[:, 2]

                if not np.all(np.isfinite(concentration)):
                    exploded_files += 1
                    continue

                if np.max(np.abs(concentration)) > MAX_ABS_ALLOWED:
                    exploded_files += 1
                    continue

                clean_values.append(concentration)
                valid_files += 1

            except:
                continue


clean_values = np.concatenate(clean_values)

print("Total .dat files :", total_files)
print("Valid files      :", valid_files)
print("Exploded files   :", exploded_files)

print("\nMinimum :", np.min(clean_values))
print("Maximum :", np.max(clean_values))

print("\nPercentiles:")

for p in [
    0.01,
    0.1,
    1,
    5,
    25,
    50,
    75,
    95,
    99,
    99.5,
    99.9,
    99.99
]:
    print(
        f"{p}% :",
        np.percentile(clean_values, p)
    )


# In[7]:


# CHECK FILES USING SAME TRAINING ACCEPTANCE RANGE


MIN_ALLOWED = -0.10
MAX_ALLOWED = 1.60

total_files = 0
accepted_files = 0
rejected_files = 0

below_min_files = 0
above_max_files = 0

for case_folder in os.listdir(SIM_ROOT):

    case_path = os.path.join(SIM_ROOT, case_folder)

    if not os.path.isdir(case_path):
        continue

    for sim_folder in os.listdir(case_path):

        sim_path = os.path.join(case_path, sim_folder)

        if not os.path.isdir(sim_path):
            continue

        for filename in os.listdir(sim_path):

            if not filename.lower().endswith(".dat"):
                continue

            total_files += 1

            dat_path = os.path.join(
                sim_path,
                filename
            )

            try:
                data = np.loadtxt(dat_path)

                if data.ndim != 2 or data.shape[1] != 3:
                    rejected_files += 1
                    continue

                concentration = data[:, 2]

                if not np.all(np.isfinite(concentration)):
                    rejected_files += 1
                    continue

                file_min = np.min(concentration)
                file_max = np.max(concentration)

                if file_min < MIN_ALLOWED:
                    below_min_files += 1
                    rejected_files += 1
                    continue

                if file_max > MAX_ALLOWED:
                    above_max_files += 1
                    rejected_files += 1
                    continue

                accepted_files += 1

            except:
                rejected_files += 1


print("Total files      :", total_files)
print("Accepted files   :", accepted_files)
print("Rejected files   :", rejected_files)
print("Below -0.10      :", below_min_files)
print("Above 1.60       :", above_max_files)


# In[8]:


# CHECK EXACT REJECTION REASONS

MIN_ALLOWED = -0.10
MAX_ALLOWED = 1.60

counts = {
    "accepted": 0,
    "below_min": 0,
    "above_max": 0,
    "nan_inf": 0,
    "wrong_shape": 0,
    "read_error": 0
}

for case_folder in os.listdir(SIM_ROOT):

    case_path = os.path.join(SIM_ROOT, case_folder)

    if not os.path.isdir(case_path):
        continue

    for sim_folder in os.listdir(case_path):

        sim_path = os.path.join(case_path, sim_folder)

        if not os.path.isdir(sim_path):
            continue

        for filename in os.listdir(sim_path):

            if not filename.lower().endswith(".dat"):
                continue

            dat_path = os.path.join(
                sim_path,
                filename
            )

            try:
                data = np.loadtxt(dat_path)

            except:
                counts["read_error"] += 1
                continue


            if data.ndim != 2 or data.shape[1] != 3:
                counts["wrong_shape"] += 1
                continue


            concentration = data[:, 2]


            if not np.all(np.isfinite(concentration)):
                counts["nan_inf"] += 1
                continue


            file_min = np.min(concentration)
            file_max = np.max(concentration)


            if file_min < MIN_ALLOWED:
                counts["below_min"] += 1
                continue


            if file_max > MAX_ALLOWED:
                counts["above_max"] += 1
                continue


            counts["accepted"] += 1


print("Accepted     :", counts["accepted"])
print("Below -0.10  :", counts["below_min"])
print("Above 1.60   :", counts["above_max"])
print("NaN / Inf    :", counts["nan_inf"])
print("Wrong shape  :", counts["wrong_shape"])
print("Read error   :", counts["read_error"])

print(
    "\nTotal checked:",
    sum(counts.values())
)


# In[9]:


import re

# Add all correction files here
CORRECTION_FILES = [
    r"D:\VIT model fusion\updated_simu\Simulation_testdescription\test_dataset_description\corrected_sims_v0.txt",
    r"D:\VIT model fusion\updated_simu\Simulation_testdescription\test_dataset_description\corrected_sims_v1.txt",
    r"D:\VIT model fusion\updated_simu\Simulation_testdescription\test_dataset_description\corrected_sims_v2.txt",
]


def read_corrections(file_path):
    corrections = {}

    pattern = re.compile(
        r"Simulation of image\s+(\d+)"
        r"\s+at location x=([-\d.]+),\s*y=([-\d.]+)"
        r"\s+corrected successfully\s+\(was y=([-\d.]+)\)",
        re.IGNORECASE
    )

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:

            match = pattern.search(line)

            if match:
                case_id = int(match.group(1))
                x = int(float(match.group(2)))
                new_y = int(float(match.group(3)))
                old_y = int(float(match.group(4)))

                key = (case_id, x, old_y)
                value = (x, new_y)

                corrections[key] = value

    return corrections


# ---------------------------------------------
# COMBINE ALL CORRECTION FILES
# ---------------------------------------------

CORRECTIONS = {}
conflicts = []

for file_path in CORRECTION_FILES:

    current_corrections = read_corrections(file_path)

    print(
        file_path,
        "->",
        len(current_corrections),
        "corrections"
    )

    for key, value in current_corrections.items():

        # Same correction key already exists
        if key in CORRECTIONS:

            # Different corrected value = conflict
            if CORRECTIONS[key] != value:
                conflicts.append(
                    (
                        key,
                        CORRECTIONS[key],
                        value,
                        file_path
                    )
                )

        else:
            CORRECTIONS[key] = value


print("\nTotal combined corrections:", len(CORRECTIONS))
print("Number of conflicts:", len(conflicts))


if conflicts:
    print("\nConflicts found:")

    for conflict in conflicts:
        print(conflict)

else:
    print("No conflicting corrections found.")


print("\nFirst 10 combined corrections:")

for key, value in list(CORRECTIONS.items())[:10]:
    print(key, "->", value)


# In[10]:


# SEPARATE OLD AND NEW CORRECTED LOCATIONS


OLD_CORRECTED_LOCATIONS = {}
NEW_CORRECTED_LOCATIONS = {}


for (
    case_id,
    old_x,
    old_y
), (
    new_x,
    new_y
) in CORRECTIONS.items():

    # If old and new location are identical, ignore
    if (
        old_x,
        old_y
    ) == (
        new_x,
        new_y
    ):
        continue


    # Store old incorrect location
    OLD_CORRECTED_LOCATIONS.setdefault(
        case_id,
        set()
    ).add(
        (
            old_x,
            old_y
        )
    )


    # Store new corrected location
    NEW_CORRECTED_LOCATIONS.setdefault(
        case_id,
        set()
    ).add(
        (
            new_x,
            new_y
        )
    )


print(
    "Cases with corrected locations:",
    len(OLD_CORRECTED_LOCATIONS)
)

print(
    "Total old incorrect locations:",
    sum(
        len(v)
        for v in OLD_CORRECTED_LOCATIONS.values()
    )
)

print(
    "Total new corrected locations:",
    sum(
        len(v)
        for v in NEW_CORRECTED_LOCATIONS.values()
    )
)


print("\nFirst few corrected cases:")

for case_id in list(
    OLD_CORRECTED_LOCATIONS.keys()
)[:10]:

    print(
        "Case:",
        case_id,
        "| old:",
        OLD_CORRECTED_LOCATIONS[case_id],
        "| new:",
        NEW_CORRECTED_LOCATIONS.get(
            case_id,
            set()
        )
    )


# In[11]:


# ORIGINAL / INITIAL SIMULATION LOCATIONS

INITIAL_LOCATIONS = {
    (20, 110),
    (20, 125),
    (20, 135),
    (25, 140),
    (25, 115),
    (30, 120),
    (30, 150),
    (35, 105),
    (35, 145),
    (40, 125),
}

print("Number of initial locations:", len(INITIAL_LOCATIONS))

print("\nInitial locations:")
for loc in sorted(INITIAL_LOCATIONS):
    print(loc)


# In[12]:


# CHECK CORRECTIONS THAT DO NOT START FROM INITIAL LOCATIONS


NON_INITIAL_OLD = []

for case_id, old_locations in OLD_CORRECTED_LOCATIONS.items():

    for old_loc in old_locations:

        if old_loc not in INITIAL_LOCATIONS:

            NON_INITIAL_OLD.append(
                (
                    case_id,
                    old_loc,
                    NEW_CORRECTED_LOCATIONS.get(case_id, set())
                )
            )


print(
    "Corrections whose OLD location is not in initial locations:",
    len(NON_INITIAL_OLD)
)

print("\nDetails:")

for item in NON_INITIAL_OLD:
    print(item)


# In[16]:


# BUILD FINAL LOCATIONS FOR EACH TEST CASE


FINAL_LOCATIONS_BY_CASE = {}

for case_id in sorted(case_to_patient.keys()):

    final_locations = set()

    for x, y in INITIAL_LOCATIONS:

        key = (case_id, x, y)

        # Use corrected location if correction exists
        if key in CORRECTIONS:

            corrected_location = CORRECTIONS[key]

            final_locations.add(
                corrected_location
            )

        else:

            final_locations.add(
                (x, y)
            )

    FINAL_LOCATIONS_BY_CASE[case_id] = final_locations


# CHECK RESULTS

print(
    "Total test cases:",
    len(FINAL_LOCATIONS_BY_CASE)
)

problem_cases = []

for case_id, locations in FINAL_LOCATIONS_BY_CASE.items():

    if len(locations) != 10:

        problem_cases.append(
            (
                case_id,
                len(locations),
                sorted(locations)
            )
        )


print(
    "Cases not having exactly 10 final locations:",
    len(problem_cases)
)

if problem_cases:

    for item in problem_cases:
        print(item)

else:
    print("All cases have exactly 10 final locations.")


# In[17]:


# CHECK .DAT FILES ONLY FOR FINAL TEST LOCATIONS


MIN_ALLOWED = -0.10
MAX_ALLOWED = 1.60

counts = {
    "total": 0,
    "accepted": 0,
    "nan_inf": 0,
    "below_min": 0,
    "above_max": 0,
    "wrong_shape": 0,
    "read_error": 0
}

for case_folder in os.listdir(SIM_ROOT):

    case_path = os.path.join(SIM_ROOT, case_folder)

    if not os.path.isdir(case_path):
        continue

    # Extract case ID from folder name
    case_match = re.search(r"(\d+)", case_folder)

    if not case_match:
        continue

    case_id = int(case_match.group(1))

    if case_id not in FINAL_LOCATIONS_BY_CASE:
        continue

    final_locations = FINAL_LOCATIONS_BY_CASE[case_id]


    for sim_folder in os.listdir(case_path):

        sim_path = os.path.join(case_path, sim_folder)

        if not os.path.isdir(sim_path):
            continue

        match = re.search(
            r"sim_x(-?\d+)y(-?\d+)",
            sim_folder,
            re.IGNORECASE
        )

        if not match:
            continue

        x = int(match.group(1))
        y = int(match.group(2))

        # Ignore old / incorrect locations
        if (x, y) not in final_locations:
            continue


        for filename in os.listdir(sim_path):

            if not filename.lower().endswith(".dat"):
                continue

            counts["total"] += 1

            dat_path = os.path.join(
                sim_path,
                filename
            )

            try:
                data = np.loadtxt(dat_path)

            except:
                counts["read_error"] += 1
                continue


            if data.ndim != 2 or data.shape[1] != 3:

                counts["wrong_shape"] += 1
                continue


            concentration = data[:, 2]


            if not np.all(np.isfinite(concentration)):

                counts["nan_inf"] += 1
                continue


            file_min = np.min(concentration)
            file_max = np.max(concentration)


            if file_min < MIN_ALLOWED:

                counts["below_min"] += 1
                continue


            if file_max > MAX_ALLOWED:

                counts["above_max"] += 1
                continue


            counts["accepted"] += 1


print("Final-location .dat files :", counts["total"])
print("Accepted                  :", counts["accepted"])
print("NaN / Inf                 :", counts["nan_inf"])
print("Below -0.10               :", counts["below_min"])
print("Above 1.60                :", counts["above_max"])
print("Wrong shape               :", counts["wrong_shape"])
print("Read error                :", counts["read_error"])


# In[19]:


# CHECK NUMBER OF .DAT FILES PER FINAL CASE/LOCATION

EXPECTED_FILES_PER_LOCATION = 11

missing_folders = []
incomplete_locations = []
complete_locations = 0

for case_id in sorted(FINAL_LOCATIONS_BY_CASE.keys()):

    # Find case folder
    case_path = None

    for case_folder in os.listdir(SIM_ROOT):

        match = re.search(r"(\d+)", case_folder)

        if match and int(match.group(1)) == case_id:

            candidate = os.path.join(
                SIM_ROOT,
                case_folder
            )

            if os.path.isdir(candidate):
                case_path = candidate
                break


    for x, y in sorted(FINAL_LOCATIONS_BY_CASE[case_id]):

        location_folder = None

        if case_path is not None:

            for sim_folder in os.listdir(case_path):

                match = re.search(
                    r"sim_x(-?\d+)y(-?\d+)",
                    sim_folder,
                    re.IGNORECASE
                )

                if match:

                    fx = int(match.group(1))
                    fy = int(match.group(2))

                    if (fx, fy) == (x, y):

                        location_folder = os.path.join(
                            case_path,
                            sim_folder
                        )
                        break


        if location_folder is None:

            missing_folders.append(
                (case_id, x, y)
            )

            continue


        dat_files = [
            f
            for f in os.listdir(location_folder)
            if f.lower().endswith(".dat")
        ]


        if len(dat_files) == EXPECTED_FILES_PER_LOCATION:

            complete_locations += 1

        else:

            incomplete_locations.append(
                (
                    case_id,
                    (x, y),
                    len(dat_files)
                )
            )


print(
    "Complete locations with 11 files:",
    complete_locations
)

print(
    "Missing location folders:",
    len(missing_folders)
)

print(
    "Locations with fewer/more than 11 files:",
    len(incomplete_locations)
)


print("\nFirst 20 incomplete locations:")

for item in incomplete_locations[:20]:
    print(item)


print("\nFirst 20 missing folders:")

for item in missing_folders[:20]:
    print(item)


# In[20]:


# LOAD ALL 3 TEST FAILED SIMULATION SUMMARY FILES


import os

FAILED_SUMMARY_FILES = [
    r"D:\VIT model fusion\updated_simu\Simulation_testdescription\test_dataset_description\failed_sims_v0.txt",
    r"D:\VIT model fusion\updated_simu\Simulation_testdescription\test_dataset_description\failed_sims_v1.txt",
    r"D:\VIT model fusion\updated_simu\Simulation_testdescription\test_dataset_description\failed_sims_v2.txt",
]


# ------------------------------------------------------------
# CHECK ALL FILES
# ------------------------------------------------------------

for file_path in FAILED_SUMMARY_FILES:

    print(
        file_path,
        "-> exists:",
        os.path.isfile(file_path)
    )


# ------------------------------------------------------------
# READ ALL FILES
# ------------------------------------------------------------

FAILED_SUMMARY_LINES = []

for file_path in FAILED_SUMMARY_FILES:

    if not os.path.isfile(file_path):
        print("\nFile not found:", file_path)
        continue

    with open(
        file_path,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        current_lines = [
            line.strip()
            for line in f
            if line.strip()
        ]

    print(
        "\n",
        os.path.basename(file_path),
        "->",
        len(current_lines),
        "non-empty lines"
    )

    FAILED_SUMMARY_LINES.extend(
        current_lines
    )


print(
    "\nTotal combined non-empty lines:",
    len(FAILED_SUMMARY_LINES)
)


# ------------------------------------------------------------
# SHOW FIRST 40 COMBINED LINES
# ------------------------------------------------------------

print("\nFirst 40 combined lines:\n")

for line in FAILED_SUMMARY_LINES[:40]:
    print(line)


# In[21]:


# ============================================================
# PARSE FAILED SUMMARIES AND COMPARE WITH FINAL LOCATIONS
# ============================================================

FAILED_LOCATIONS = set()
FAILED_REASONS = {}

pattern = re.compile(
    r"Simulation of image\s+(\d+)"
    r"\s+at location x=([-\d.]+),\s*y=([-\d.]+)"
    r"\s+(crashed|timed out)",
    re.IGNORECASE
)


for line in FAILED_SUMMARY_LINES:

    match = pattern.search(line)

    if not match:
        continue

    case_id = int(match.group(1))
    x = int(float(match.group(2)))
    y = int(float(match.group(3)))
    reason = match.group(4).lower()

    key = (case_id, x, y)

    FAILED_LOCATIONS.add(key)

    FAILED_REASONS.setdefault(
        key,
        set()
    ).add(reason)


print(
    "Unique failed case-locations:",
    len(FAILED_LOCATIONS)
)


# ============================================================
# KEEP ONLY FAILURES THAT ARE STILL FINAL LOCATIONS
# ============================================================

FAILED_FINAL_LOCATIONS = set()

for case_id, x, y in FAILED_LOCATIONS:

    if case_id not in FINAL_LOCATIONS_BY_CASE:
        continue

    if (x, y) in FINAL_LOCATIONS_BY_CASE[case_id]:

        FAILED_FINAL_LOCATIONS.add(
            (case_id, x, y)
        )


print(
    "Failed records belonging to final locations:",
    len(FAILED_FINAL_LOCATIONS)
)


# ============================================================
# COMPARE WITH MISSING FOLDERS
# ============================================================

MISSING_SET = set(missing_folders)

missing_explained_by_failed_log = (
    MISSING_SET & FAILED_FINAL_LOCATIONS
)

missing_not_in_failed_log = (
    MISSING_SET - FAILED_FINAL_LOCATIONS
)


print(
    "\nMissing folders:",
    len(MISSING_SET)
)

print(
    "Missing folders recorded in failed logs:",
    len(missing_explained_by_failed_log)
)

print(
    "Missing folders NOT recorded in failed logs:",
    len(missing_not_in_failed_log)
)


# ============================================================
# COMPARE WITH INCOMPLETE LOCATIONS
# ============================================================

INCOMPLETE_SET = {
    (
        case_id,
        location[0],
        location[1]
    )
    for case_id, location, n_files
    in incomplete_locations
}

incomplete_explained_by_failed_log = (
    INCOMPLETE_SET & FAILED_FINAL_LOCATIONS
)

incomplete_not_in_failed_log = (
    INCOMPLETE_SET - FAILED_FINAL_LOCATIONS
)


print(
    "\nIncomplete locations:",
    len(INCOMPLETE_SET)
)

print(
    "Incomplete locations recorded in failed logs:",
    len(incomplete_explained_by_failed_log)
)

print(
    "Incomplete locations NOT recorded in failed logs:",
    len(incomplete_not_in_failed_log)
)


print("\nFirst 20 missing locations not found in failed logs:")

for item in sorted(missing_not_in_failed_log)[:20]:
    print(item)


print("\nFirst 20 incomplete locations not found in failed logs:")

for item in sorted(incomplete_not_in_failed_log)[:20]:
    print(item)


# In[22]:


# CHECK VALID FILES BY SOLUTION / TIME STEP


from collections import Counter

MIN_ALLOWED = -0.10
MAX_ALLOWED = 1.60

solution_counts = Counter()
unknown_filenames = []

for case_folder in os.listdir(SIM_ROOT):

    case_path = os.path.join(SIM_ROOT, case_folder)

    if not os.path.isdir(case_path):
        continue

    case_match = re.search(r"(\d+)", case_folder)

    if not case_match:
        continue

    case_id = int(case_match.group(1))

    if case_id not in FINAL_LOCATIONS_BY_CASE:
        continue

    final_locations = FINAL_LOCATIONS_BY_CASE[case_id]

    for sim_folder in os.listdir(case_path):

        sim_path = os.path.join(case_path, sim_folder)

        if not os.path.isdir(sim_path):
            continue

        loc_match = re.search(
            r"sim_x(-?\d+)y(-?\d+)",
            sim_folder,
            re.IGNORECASE
        )

        if not loc_match:
            continue

        x = int(loc_match.group(1))
        y = int(loc_match.group(2))

        if (x, y) not in final_locations:
            continue

        for filename in os.listdir(sim_path):

            if not filename.lower().endswith(".dat"):
                continue

            dat_path = os.path.join(sim_path, filename)

            try:
                data = np.loadtxt(dat_path)
            except:
                continue

            if data.ndim != 2 or data.shape[1] != 3:
                continue

            concentration = data[:, 2]

            if not np.all(np.isfinite(concentration)):
                continue

            if np.min(concentration) < MIN_ALLOWED:
                continue

            if np.max(concentration) > MAX_ALLOWED:
                continue

            # Extract solution number
            match = re.search(
                r"solution[_-]?(\d+)",
                filename,
                re.IGNORECASE
            )

            if match:

                solution_id = int(match.group(1))
                solution_counts[solution_id] += 1

            else:

                unknown_filenames.append(filename)


print("Valid files by solution step:\n")

for solution_id in sorted(solution_counts):

    time_days = 100 + solution_id * 90

    print(
        f"solution_{solution_id:02d} "
        f"-> time = {time_days} days "
        f"-> samples = {solution_counts[solution_id]}"
    )


print(
    "\nTotal valid files:",
    sum(solution_counts.values())
)

print(
    "Unknown filename patterns:",
    len(unknown_filenames)
)


# In[25]:


# BUILD FINAL VALID TEST SAMPLE RECORDS


MIN_ALLOWED = -0.10
MAX_ALLOWED = 1.60
RHO_VALUE = 0.025

VALID_SAMPLE_RECORDS = []




case_to_image = dict(
    zip(
        mapping_df["case_id"].astype(int),
        mapping_df["renamed_filename"].astype(str)
    )
)




for case_folder in sorted(
    os.listdir(SIM_ROOT),
    key=lambda x: int(x) if x.isdigit() else 999999
):

    case_path = os.path.join(
        SIM_ROOT,
        case_folder
    )

    if not os.path.isdir(case_path):
        continue

    if not case_folder.isdigit():
        continue

    case_id = int(case_folder)

    if case_id not in FINAL_LOCATIONS_BY_CASE:
        continue

    if case_id not in case_to_patient:
        continue

    if case_id not in case_to_image:
        continue


    patient_id = case_to_patient[case_id]

    image_path = os.path.join(
        IMG_ROOT,
        case_to_image[case_id]
    )



    # SIMULATION LOCATIONS


    for sim_folder in sorted(
        os.listdir(case_path)
    ):

        sim_path = os.path.join(
            case_path,
            sim_folder
        )

        if not os.path.isdir(sim_path):
            continue


        loc_match = re.search(
            r"sim_x(-?\d+)y(-?\d+)",
            sim_folder,
            re.IGNORECASE
        )

        if not loc_match:
            continue


        x = int(loc_match.group(1))
        y = int(loc_match.group(2))


        # Only final corrected locations
        if (x, y) not in FINAL_LOCATIONS_BY_CASE[case_id]:
            continue



        # .DAT FILES


        for filename in sorted(
            os.listdir(sim_path)
        ):

            if not filename.lower().endswith(".dat"):
                continue


            step_match = re.search(
                r"solution[_-]?(\d+)",
                filename,
                re.IGNORECASE
            )

            if not step_match:
                continue


            solution_step = int(
                step_match.group(1)
            )




            time_days = (
                100
                + solution_step * 90
            )


            dat_path = os.path.join(
                sim_path,
                filename
            )




            try:

                data = np.loadtxt(
                    dat_path
                )

            except:
                continue


            if (
                data.ndim != 2
                or data.shape[1] != 3
            ):
                continue


            concentration = data[:, 2]


            if not np.all(
                np.isfinite(concentration)
            ):
                continue


            if np.min(concentration) < MIN_ALLOWED:
                continue


            if np.max(concentration) > MAX_ALLOWED:
                continue




            VALID_SAMPLE_RECORDS.append(
                {
                    "case_id": case_id,
                    "patient_id": patient_id,
                    "image_path": image_path,
                    "x": x,
                    "y": y,
                    "rho": RHO_VALUE,
                    "time": time_days,
                    "solution_step": solution_step,
                    "dat_path": dat_path
                }
            )



# CHECK


print(
    "Total valid sample records:",
    len(VALID_SAMPLE_RECORDS)
)


print("\nFirst 5 samples:")

for sample in VALID_SAMPLE_RECORDS[:5]:

    print(
        sample["case_id"],
        sample["patient_id"],
        (sample["x"], sample["y"]),
        sample["rho"],
        sample["time"],
        os.path.basename(sample["dat_path"])
    )


# In[26]:


# BUILD AND SAVE FINAL CLEAN TEST DATASET


import os
import cv2
import numpy as np
from tqdm import tqdm


# SETTINGS

EXPECTED_SHAPE = (256, 256)

MIN_ALLOWED = -0.10
MAX_ALLOWED = 1.60
MAX_ABS_ALLOWED = 1e6

EXPECTED_SAMPLES = 11490



# OUTPUT PATHS


X_IMG_PATH = os.path.join(
    SAVE_ROOT,
    "X_img_test_cleaned.npy"
)

X_PARAMS_PATH = os.path.join(
    SAVE_ROOT,
    "X_params_test_cleaned.npy"
)

Y_PATH = os.path.join(
    SAVE_ROOT,
    "Y_test_cleaned.npy"
)

CASE_IDS_PATH = os.path.join(
    SAVE_ROOT,
    "case_ids_test_cleaned.npy"
)

PATIENT_IDS_PATH = os.path.join(
    SAVE_ROOT,
    "patient_ids_test_cleaned.npy"
)



# CHECK NUMBER OF VALID RECORDS


N = len(VALID_SAMPLE_RECORDS)

print("Valid samples to save:", N)

if N != EXPECTED_SAMPLES:
    raise ValueError(
        f"Expected {EXPECTED_SAMPLES} valid samples, "
        f"but found {N}"
    )


# CHECK FOR DUPLICATE SAMPLES


sample_keys = [
    (
        int(r["case_id"]),
        int(r["x"]),
        int(r["y"]),
        int(r["solution_step"])
    )
    for r in VALID_SAMPLE_RECORDS
]

if len(sample_keys) != len(set(sample_keys)):
    raise ValueError(
        "Duplicate case/location/time samples detected."
    )

print("Duplicate samples: 0")



# FUNCTION: READ 256x256 TARGET FROM .DAT


def read_dat_as_image_256(filepath):

    data = np.loadtxt(
        filepath,
        dtype=np.float64
    )

    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(
            f"Expected 3-column .dat file, "
            f"found {data.shape}"
        )

    x_coord = data[:, 0]
    y_coord = data[:, 1]
    values = data[:, 2]


    # NaN / Inf
    if not np.all(np.isfinite(values)):
        raise ValueError(
            "Contains NaN or Inf"
        )


    # Numerical explosion safety check
    max_abs = float(
        np.max(np.abs(values))
    )

    if max_abs > MAX_ABS_ALLOWED:
        raise ValueError(
            f"Numerical explosion: {max_abs}"
        )


    # Unique grid coordinates
    unique_x = np.unique(x_coord)
    unique_y = np.unique(y_coord)

    nx = len(unique_x)
    ny = len(unique_y)


    if (ny, nx) != EXPECTED_SHAPE:
        raise ValueError(
            f"Grid shape {(ny, nx)}, "
            f"expected {EXPECTED_SHAPE}"
        )


    if nx * ny != len(values):
        raise ValueError(
            f"Grid mismatch: "
            f"{nx} x {ny} != {len(values)}"
        )


    # Convert coordinate list -> 2D map
    x_index = np.searchsorted(
        unique_x,
        x_coord
    )

    y_index = np.searchsorted(
        unique_y,
        y_coord
    )


    target = np.zeros(
        EXPECTED_SHAPE,
        dtype=np.float64
    )

    target[
        y_index,
        x_index
    ] = values


    # Same fixed cleaning limits
    t_min = float(target.min())
    t_max = float(target.max())


    if t_min < MIN_ALLOWED:
        raise ValueError(
            f"Bad minimum: {t_min}"
        )


    if t_max > MAX_ALLOWED:
        raise ValueError(
            f"Bad maximum: {t_max}"
        )


    # Accepted small negative numerical values -> 0
    target = np.clip(
        target,
        0.0,
        None
    )


    return target.astype(
        np.float32
    )



# CREATE LARGE .NPY FILES DIRECTLY ON DISK




X_img = np.lib.format.open_memmap(
    X_IMG_PATH,
    mode="w+",
    dtype=np.float32,
    shape=(N, 256, 256)
)

Y = np.lib.format.open_memmap(
    Y_PATH,
    mode="w+",
    dtype=np.float32,
    shape=(N, 256, 256)
)


# Small arrays can stay in RAM
X_params = np.zeros(
    (N, 4),
    dtype=np.float32
)

case_ids = np.zeros(
    N,
    dtype=np.int32
)

patient_ids_list = []



# IMAGE CACHE


image_cache = {}



# BUILD DATASET


Y_MIN_OBSERVED = np.inf
Y_MAX_OBSERVED = -np.inf

for i, record in enumerate(
    tqdm(
        VALID_SAMPLE_RECORDS,
        desc="Building clean TEST dataset"
    )
):

    case_id = int(
        record["case_id"]
    )

    patient_id = str(
        record["patient_id"]
    )

    x = float(
        record["x"]
    )

    y = float(
        record["y"]
    )

    rho = float(
        record["rho"]
    )

    time_days = float(
        record["time"]
    )

    image_path = record[
        "image_path"
    ]

    dat_path = record[
        "dat_path"
    ]



    # INITIAL MAMMOGRAM


    if case_id not in image_cache:

        img = cv2.imread(
            image_path,
            cv2.IMREAD_GRAYSCALE
        )

        if img is None:
            raise ValueError(
                f"Cannot read image: {image_path}"
            )

        if img.shape != EXPECTED_SHAPE:
            raise ValueError(
                f"Case {case_id}: "
                f"image shape {img.shape}, "
                f"expected {EXPECTED_SHAPE}"
            )

        img = (
            img.astype(np.float32)
            / 255.0
        )

        image_cache[case_id] = img


    X_img[i] = image_cache[
        case_id
    ]



    # TARGET TUMOR MAP


    target = read_dat_as_image_256(
        dat_path
    )

    Y[i] = target


    Y_MIN_OBSERVED = min(
        Y_MIN_OBSERVED,
        float(target.min())
    )

    Y_MAX_OBSERVED = max(
        Y_MAX_OBSERVED,
        float(target.max())
    )



    # PARAMETERS = [x, y, rho, time]


    X_params[i] = [
        x,
        y,
        rho,
        time_days
    ]


    case_ids[i] = case_id

    patient_ids_list.append(
        patient_id
    )



# SAVE SMALL ARRAYS


patient_ids = np.array(
    patient_ids_list
)

np.save(
    X_PARAMS_PATH,
    X_params
)

np.save(
    CASE_IDS_PATH,
    case_ids
)

np.save(
    PATIENT_IDS_PATH,
    patient_ids
)


# Flush large memmaps to disk
X_img.flush()
Y.flush()

del X_img
del Y



# FINAL VERIFICATION


X_img_check = np.load(
    X_IMG_PATH,
    mmap_mode="r"
)

X_params_check = np.load(
    X_PARAMS_PATH,
    mmap_mode="r"
)

Y_check = np.load(
    Y_PATH,
    mmap_mode="r"
)

case_ids_check = np.load(
    CASE_IDS_PATH,
    mmap_mode="r"
)

patient_ids_check = np.load(
    PATIENT_IDS_PATH,
    mmap_mode="r"
)


print(
    "\n================ FINAL TEST DATASET ================"
)

print(
    "X_img      :",
    X_img_check.shape,
    X_img_check.dtype
)

print(
    "X_params   :",
    X_params_check.shape,
    X_params_check.dtype
)

print(
    "Y          :",
    Y_check.shape,
    Y_check.dtype
)

print(
    "case_ids   :",
    case_ids_check.shape,
    case_ids_check.dtype
)

print(
    "patient_ids:",
    patient_ids_check.shape,
    patient_ids_check.dtype
)


print(
    "\nX_img range:",
    float(X_img_check.min()),
    float(X_img_check.max())
)

print(
    "Y range:",
    Y_MIN_OBSERVED,
    Y_MAX_OBSERVED
)

print(
    "Unique cases:",
    len(np.unique(case_ids_check))
)

print(
    "Unique patients:",
    len(np.unique(patient_ids_check))
)

print(
    "\nSaved TEST dataset to:"
)

print(SAVE_ROOT)


# In[1]:


import os
import numpy as np
import pandas as pd

# ============================================================
# PATHS
# ============================================================

DATA_DIR = r"D:\VIT model fusion\updated_simu\Clean_traindataset"

Y_PATH = os.path.join(
    DATA_DIR,
    "Y_train_cleaned.npy"
)

X_PARAMS_PATH = os.path.join(
    DATA_DIR,
    "X_params_train_cleaned.npy"
)

TRAIN_IDX_PATH = os.path.join(
    DATA_DIR,
    "train_idx.npy"
)

VAL_IDX_PATH = os.path.join(
    DATA_DIR,
    "val_idx.npy"
)

# ============================================================
# CANDIDATE THRESHOLDS
# ============================================================

THRESHOLDS = [
    0.0025,
    0.0050,
    0.0075,
    0.0100
]

# ============================================================
# LOAD DATA
# ============================================================

Y = np.load(
    Y_PATH,
    mmap_mode="r"
)

X_params = np.load(
    X_PARAMS_PATH,
    mmap_mode="r"
)

train_idx = np.load(
    TRAIN_IDX_PATH
)

val_idx = np.load(
    VAL_IDX_PATH
)

print("Y shape:", Y.shape)
print("X_params shape:", X_params.shape)
print("Train samples:", len(train_idx))
print("Validation samples:", len(val_idx))

# Time is column 4 -> index 3
times = X_params[:, 3]

unique_times = np.sort(
    np.unique(times)
)

print("\nAvailable times:")
print(unique_times)

# ============================================================
# ANALYSIS FUNCTION
# ============================================================

def analyze_split(split_name, indices):

    rows = []

    print("\n" + "=" * 90)
    print(split_name)
    print("=" * 90)

    for t in unique_times:

        time_indices = indices[
            np.isclose(
                times[indices],
                t
            )
        ]

        if len(time_indices) == 0:
            continue

        # ----------------------------------------------------
        # Maximum concentration of each sample
        # ----------------------------------------------------

        max_values = []

        for idx in time_indices:

            y = np.asarray(
                Y[idx],
                dtype=np.float32
            )

            max_values.append(
                float(y.max())
            )

        max_values = np.array(
            max_values,
            dtype=np.float32
        )

        print(
            f"\nTIME = {int(round(t))} days"
        )

        print(
            f"Samples = {len(time_indices)}"
        )

        print(
            "GT max concentration:"
        )

        print(
            f"  Min    = {max_values.min():.6f}"
        )

        print(
            f"  Median = {np.median(max_values):.6f}"
        )

        print(
            f"  Mean   = {max_values.mean():.6f}"
        )

        print(
            f"  Max    = {max_values.max():.6f}"
        )

        # ----------------------------------------------------
        # TEST EACH REFERENCE THRESHOLD
        # ----------------------------------------------------

        for threshold in THRESHOLDS:

            empty_count = 0
            positive_pixel_counts = []

            for idx in time_indices:

                y = np.asarray(
                    Y[idx],
                    dtype=np.float32
                )

                positive_pixels = int(
                    (
                        y > threshold
                    ).sum()
                )

                positive_pixel_counts.append(
                    positive_pixels
                )

                if positive_pixels == 0:
                    empty_count += 1

            positive_pixel_counts = np.array(
                positive_pixel_counts
            )

            total = len(
                time_indices
            )

            empty_percent = (
                100.0
                *
                empty_count
                /
                total
            )

            nonempty_percent = (
                100.0
                -
                empty_percent
            )

            mean_positive = float(
                positive_pixel_counts.mean()
            )

            median_positive = float(
                np.median(
                    positive_pixel_counts
                )
            )

            print(
                f"  Threshold {threshold:.4f} | "
                f"Empty = {empty_percent:6.2f}% | "
                f"Non-empty = {nonempty_percent:6.2f}% | "
                f"Mean positive pixels = {mean_positive:8.1f}"
            )

            rows.append(
                {
                    "split": split_name,
                    "time": int(round(t)),
                    "threshold": threshold,
                    "samples": total,
                    "empty_masks": empty_count,
                    "empty_percent": empty_percent,
                    "nonempty_percent": nonempty_percent,
                    "mean_positive_pixels": mean_positive,
                    "median_positive_pixels": median_positive,
                    "mean_max_concentration": float(
                        max_values.mean()
                    ),
                    "median_max_concentration": float(
                        np.median(max_values)
                    ),
                    "minimum_max_concentration": float(
                        max_values.min()
                    ),
                    "maximum_max_concentration": float(
                        max_values.max()
                    )
                }
            )

    return rows


# ============================================================
# TRAINING ANALYSIS
# ============================================================

train_rows = analyze_split(
    "TRAIN",
    train_idx
)

# ============================================================
# VALIDATION ANALYSIS
# ============================================================

val_rows = analyze_split(
    "VALIDATION",
    val_idx
)

# ============================================================
# SAVE RESULTS
# ============================================================

all_rows = (
    train_rows
    +
    val_rows
)

df = pd.DataFrame(
    all_rows
)

save_path = os.path.join(
    DATA_DIR,
    "ground_truth_threshold_distribution_analysis.csv"
)

df.to_csv(
    save_path,
    index=False
)

print("\n" + "=" * 90)
print("ANALYSIS COMPLETE")
print("=" * 90)

print(
    "\nSaved CSV:"
)

print(
    save_path
)


# In[ ]:




