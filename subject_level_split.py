import os
import pandas as pd

from sklearn.model_selection import train_test_split


# ============================================================
# PATHS
# ============================================================

INPUT_FILE = (
    r"C:\Users\Owner\Desktop\Alzheimer-XAI"
    r"\data\metadata\OASIS_master_dataset.csv"
)

OUTPUT_FILE = (
    r"C:\Users\Owner\Desktop\Alzheimer-XAI"
    r"\data\metadata\OASIS_subject_split.csv"
)


# ============================================================
# LOAD MASTER DATASET
# ============================================================

print("=" * 60)
print("LOADING MASTER DATASET")
print("=" * 60)

df = pd.read_csv(INPUT_FILE)

print("Total MRI records:", len(df))
print("Unique subjects:", df["Subject_ID"].nunique())


# ============================================================
# KEEP ONLY CONFIRMED LABELS
# ============================================================

labeled = df[
    df["Class"].isin(["CN", "MCI", "AD"])
].copy()

unlabeled = df[
    df["Class"] == "UNLABELED"
].copy()

print("\nLabeled MRI records:", len(labeled))
print("Unlabeled MRI records:", len(unlabeled))

print("\nLabeled class distribution:")
print(labeled["Class"].value_counts())


# ============================================================
# CREATE SUBJECT-LEVEL TABLE
# ============================================================

print("\n" + "=" * 60)
print("CREATING SUBJECT-LEVEL DATA")
print("=" * 60)

# Each subject should have only one class.
subject_df = (
    labeled[
        ["Subject_ID", "Class"]
    ]
    .drop_duplicates()
    .copy()
)

print("Unique labeled subjects:", len(subject_df))

# Check that no subject has multiple classes
class_counts = (
    subject_df.groupby("Subject_ID")["Class"]
    .nunique()
)

conflicting = class_counts[class_counts > 1]

print(
    "Subjects with conflicting classes:",
    len(conflicting)
)

if len(conflicting) > 0:
    raise ValueError(
        "Some subjects have conflicting labels. "
        "Fix this before splitting."
    )


# ============================================================
# TRAIN + TEMP SPLIT
# ============================================================

print("\n" + "=" * 60)
print("CREATING TRAIN / TEMP SPLIT")
print("=" * 60)

train_subjects, temp_subjects = train_test_split(
    subject_df,
    test_size=0.20,
    stratify=subject_df["Class"],
    random_state=42
)


# ============================================================
# VALIDATION + TEST SPLIT
# ============================================================

print("\n" + "=" * 60)
print("CREATING VALIDATION / TEST SPLIT")
print("=" * 60)

val_subjects, test_subjects = train_test_split(
    temp_subjects,
    test_size=0.50,
    stratify=temp_subjects["Class"],
    random_state=42
)


# ============================================================
# ASSIGN SPLIT
# ============================================================

train_subjects = train_subjects.copy()
val_subjects = val_subjects.copy()
test_subjects = test_subjects.copy()

train_subjects["Split"] = "train"
val_subjects["Split"] = "val"
test_subjects["Split"] = "test"


subject_split = pd.concat(
    [
        train_subjects,
        val_subjects,
        test_subjects
    ],
    ignore_index=True
)


# ============================================================
# MERGE SPLIT BACK TO MRI RECORDS
# ============================================================

labeled = labeled.drop(
    columns=["Split"],
    errors="ignore"
)

labeled = labeled.merge(
    subject_split[
        ["Subject_ID", "Split"]
    ],
    on="Subject_ID",
    how="left"
)


# ============================================================
# KEEP UNLABELED RECORDS SEPARATE
# ============================================================

unlabeled["Split"] = "unlabeled"


final_df = pd.concat(
    [
        labeled,
        unlabeled
    ],
    ignore_index=True
)


# ============================================================
# CHECK SPLIT DISTRIBUTION
# ============================================================

print("\n" + "=" * 60)
print("SUBJECT-LEVEL SPLIT")
print("=" * 60)

print(
    subject_split["Split"]
    .value_counts()
)


print("\n" + "=" * 60)
print("CLASS DISTRIBUTION BY SPLIT")
print("=" * 60)

print(
    pd.crosstab(
        subject_split["Split"],
        subject_split["Class"]
    )
)


# ============================================================
# CHECK FOR SUBJECT LEAKAGE
# ============================================================

print("\n" + "=" * 60)
print("SUBJECT LEAKAGE CHECK")
print("=" * 60)

train_ids = set(
    train_subjects["Subject_ID"]
)

val_ids = set(
    val_subjects["Subject_ID"]
)

test_ids = set(
    test_subjects["Subject_ID"]
)

print(
    "Train ∩ Validation:",
    len(train_ids & val_ids)
)

print(
    "Train ∩ Test:",
    len(train_ids & test_ids)
)

print(
    "Validation ∩ Test:",
    len(val_ids & test_ids)
)


if (
    len(train_ids & val_ids) > 0
    or len(train_ids & test_ids) > 0
    or len(val_ids & test_ids) > 0
):
    raise ValueError(
        "SUBJECT LEAKAGE DETECTED!"
    )


# ============================================================
# MRI RECORD DISTRIBUTION
# ============================================================

print("\n" + "=" * 60)
print("MRI RECORDS BY SPLIT")
print("=" * 60)

print(
    final_df["Split"]
    .value_counts()
)


print("\nMRI records by class and split:")

print(
    pd.crosstab(
        final_df[
            final_df["Split"] != "unlabeled"
        ]["Split"],
        final_df[
            final_df["Split"] != "unlabeled"
        ]["Class"]
    )
)


# ============================================================
# SAVE
# ============================================================

final_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 60)
print("SAVED")
print("=" * 60)

print(OUTPUT_FILE)