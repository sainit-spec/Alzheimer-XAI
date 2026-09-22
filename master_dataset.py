import os
import pandas as pd

# ============================================================
# PATHS
# ============================================================

MRI_ROOT = r"D:\oasis\extracted"

EXCEL_FILE = (
    r"C:\Users\Owner\Downloads"
    r"\oasis_cross-sectional-5708aa0a98d82080 (1).xlsx"
)

INVENTORY_FILE = r"D:\oasis\OASIS_all_10_discs_inventory.csv"

OUTPUT_FILE = r"D:\oasis\OASIS_master_dataset.csv"


# ============================================================
# LOAD INVENTORY
# ============================================================

print("=" * 60)
print("LOADING MRI INVENTORY")
print("=" * 60)

inventory = pd.read_csv(INVENTORY_FILE)

print("MRI folders:", len(inventory))
print("Unique subjects:", inventory["Subject_ID"].nunique())


# ============================================================
# LOAD CLINICAL DATA
# ============================================================

print("\n" + "=" * 60)
print("LOADING CLINICAL DATA")
print("=" * 60)

clinical = pd.read_excel(EXCEL_FILE)

print("Clinical rows:", len(clinical))

# Convert CDR to numeric
clinical["CDR"] = pd.to_numeric(
    clinical["CDR"],
    errors="coerce"
)


# ============================================================
# MERGE MRI + CLINICAL
# ============================================================

print("\n" + "=" * 60)
print("MERGING MRI + CLINICAL DATA")
print("=" * 60)

master = inventory.merge(
    clinical,
    left_on="MRI_ID",
    right_on="ID",
    how="left"
)


# ============================================================
# CREATE 3-CLASS LABEL
# ============================================================

def assign_class(cdr):

    if pd.isna(cdr):
        return "UNLABELED"

    elif cdr == 0:
        return "CN"

    elif cdr == 0.5:
        return "MCI"

    elif cdr >= 1:
        return "AD"

    else:
        return "UNLABELED"


master["Class"] = master["CDR"].apply(assign_class)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("MASTER DATASET SUMMARY")
print("=" * 60)

print("Total MRI folders:", len(master))

print(
    "Unique subjects:",
    master["Subject_ID"].nunique()
)

print("\nClass distribution:")
print(
    master["Class"]
    .value_counts()
)


# ============================================================
# CHECK CDR DISTRIBUTION
# ============================================================

print("\n" + "=" * 60)
print("CDR DISTRIBUTION")
print("=" * 60)

print(
    master["CDR"]
    .value_counts(dropna=False)
    .sort_index()
)


# ============================================================
# CHECK MULTIPLE MRI SESSIONS
# ============================================================

print("\n" + "=" * 60)
print("SUBJECTS WITH MULTIPLE MRI SESSIONS")
print("=" * 60)

session_counts = (
    master.groupby("Subject_ID")
    .size()
)

print(
    session_counts
    .value_counts()
    .sort_index()
)


# ============================================================
# CHECK LABEL CONSISTENCY WITHIN SUBJECT
# ============================================================

print("\n" + "=" * 60)
print("SUBJECT LABEL CONSISTENCY CHECK")
print("=" * 60)

label_counts = (
    master.groupby("Subject_ID")["Class"]
    .nunique()
)

inconsistent = label_counts[label_counts > 1]

print(
    "Subjects with conflicting labels:",
    len(inconsistent)
)

if len(inconsistent) > 0:

    print("\nConflicting subjects:")

    print(
        master[
            master["Subject_ID"].isin(
                inconsistent.index
            )
        ][
            ["Subject_ID", "MRI_ID", "CDR", "Class"]
        ].to_string(index=False)
    )


# ============================================================
# SELECT IMPORTANT COLUMNS FIRST
# ============================================================

important_columns = [
    "Subject_ID",
    "MRI_ID",
    "Disc",
    "MRI_Path",
    "CDR",
    "Class",
    "M/F",
    "Age",
    "Educ",
    "SES",
    "MMSE",
    "eTIV",
    "nWBV",
    "ASF",
    "Delay"
]

# Keep only columns that actually exist
important_columns = [
    col for col in important_columns
    if col in master.columns
]

master = master[important_columns]


# ============================================================
# SAVE
# ============================================================

master.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 60)
print("SAVED")
print("=" * 60)

print(OUTPUT_FILE)