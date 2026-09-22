import os
import re
import pandas as pd
import nibabel as nib


# ============================================================
# PATHS
# ============================================================

CSV_FILE = (
    r"C:\Users\Owner\Desktop\Alzheimer-XAI"
    r"\data\metadata\OASIS_subject_split.csv"
)

OUTPUT_FILE = (
    r"C:\Users\Owner\Desktop\Alzheimer-XAI"
    r"\data\metadata\OASIS_mpr_audit.csv"
)


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

df = pd.read_csv(CSV_FILE)

df = df[
    df["Split"].isin(["train", "val", "test"])
].copy()

print("Labelled MRI sessions:", len(df))


# ============================================================
# FIND ALL IMG FILES
# ============================================================

def find_img_files(folder):

    found = []

    for root, dirs, files in os.walk(folder):

        for file in files:

            if file.lower().endswith(".img"):
                found.append(
                    os.path.join(root, file)
                )

    return sorted(found)


# ============================================================
# INSPECT HEADER ONLY
# ============================================================

records = []

print("\n" + "=" * 60)
print("INSPECTING MPR FILE HEADERS")
print("=" * 60)

for counter, (_, row) in enumerate(df.iterrows(), start=1):

    subject_id = row["Subject_ID"]
    mri_id = row["MRI_ID"]
    split = row["Split"]
    class_name = row["Class"]
    folder = row["MRI_Path"]

    image_files = find_img_files(folder)

    print(
        f"[{counter}/{len(df)}] {mri_id} -> "
        f"{len(image_files)} IMG files"
    )

    for image_file in image_files:

        filename = os.path.basename(image_file)

        match = re.search(
            r"mpr-(\d+)",
            filename,
            re.IGNORECASE
        )

        if match:
            mpr_number = int(match.group(1))
        else:
            mpr_number = None

        try:

            # IMPORTANT:
            # This reads the header without loading
            # the complete MRI voxel array.

            img = nib.load(
                image_file,
                mmap=True
            )

            shape = img.shape

            zooms = img.header.get_zooms()

            orientation = "".join(
                nib.aff2axcodes(img.affine)
            )

            datatype = str(
                img.header.get_data_dtype()
            )

            records.append({

                "Subject_ID": subject_id,
                "MRI_ID": mri_id,
                "Split": split,
                "Class": class_name,

                "MPR_Number": mpr_number,

                "Filename": filename,
                "Image_File": image_file,

                "Shape": str(shape),
                "Voxel_Size": str(zooms),

                "Orientation": orientation,

                "Datatype": datatype,

                "Status": "OK"

            })

        except Exception as e:

            print(
                f"    ERROR: {filename} -> {e}"
            )

            records.append({

                "Subject_ID": subject_id,
                "MRI_ID": mri_id,
                "Split": split,
                "Class": class_name,

                "MPR_Number": mpr_number,

                "Filename": filename,
                "Image_File": image_file,

                "Shape": "",
                "Voxel_Size": "",
                "Orientation": "",
                "Datatype": "",

                "Status": "ERROR"

            })


# ============================================================
# DATAFRAME
# ============================================================

result = pd.DataFrame(records)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("MPR FILE SUMMARY")
print("=" * 60)

print("Total image files:", len(result))

print(
    "Successfully loaded:",
    (result["Status"] == "OK").sum()
)

print(
    "Errors:",
    (result["Status"] != "OK").sum()
)


# ============================================================
# MPR NUMBER
# ============================================================

print("\n" + "=" * 60)
print("MPR NUMBER DISTRIBUTION")
print("=" * 60)

print(
    result["MPR_Number"]
    .value_counts()
    .sort_index()
)


# ============================================================
# SHAPE
# ============================================================

print("\n" + "=" * 60)
print("SHAPE DISTRIBUTION")
print("=" * 60)

print(
    result[
        result["Status"] == "OK"
    ]["Shape"]
    .value_counts()
)


# ============================================================
# VOXEL SIZE
# ============================================================

print("\n" + "=" * 60)
print("VOXEL SIZE DISTRIBUTION")
print("=" * 60)

print(
    result[
        result["Status"] == "OK"
    ]["Voxel_Size"]
    .value_counts()
)


# ============================================================
# ORIENTATION
# ============================================================

print("\n" + "=" * 60)
print("ORIENTATION DISTRIBUTION")
print("=" * 60)

print(
    result[
        result["Status"] == "OK"
    ]["Orientation"]
    .value_counts()
)


# ============================================================
# DATATYPE
# ============================================================

print("\n" + "=" * 60)
print("DATATYPE DISTRIBUTION")
print("=" * 60)

print(
    result[
        result["Status"] == "OK"
    ]["Datatype"]
    .value_counts()
)


# ============================================================
# FILES PER SESSION
# ============================================================

print("\n" + "=" * 60)
print("FILES PER MRI SESSION")
print("=" * 60)

files_per_session = (
    result
    .groupby("MRI_ID")
    .size()
)

print(
    files_per_session
    .value_counts()
    .sort_index()
)


# ============================================================
# MPR-1 CHECK
# ============================================================

print("\n" + "=" * 60)
print("MPR-1 AVAILABILITY")
print("=" * 60)

mpr1_sessions = set(
    result[
        result["MPR_Number"] == 1
    ]["MRI_ID"]
)

all_sessions = set(
    df["MRI_ID"]
)

missing_mpr1 = (
    all_sessions - mpr1_sessions
)

print(
    "Sessions with MPR-1:",
    len(mpr1_sessions)
)

print(
    "Sessions without MPR-1:",
    len(missing_mpr1)
)

if missing_mpr1:

    print("\nSessions without MPR-1:")

    for x in sorted(missing_mpr1):
        print(x)


# ============================================================
# SAVE
# ============================================================

result.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 60)
print("SAVED")
print("=" * 60)

print(OUTPUT_FILE)