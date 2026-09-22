import os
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
    r"\data\metadata\OASIS_mri_geometry.csv"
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

print("Labelled MRI records:", len(df))


# ============================================================
# RECURSIVELY FIND MRI FILES
# ============================================================

def find_mri_files(folder):

    found = []

    if not os.path.exists(folder):
        return found

    for root, dirs, files in os.walk(folder):

        for file in files:

            lower = file.lower()

            if (
                lower.endswith(".nii")
                or lower.endswith(".nii.gz")
                or lower.endswith(".img")
            ):
                found.append(
                    os.path.join(root, file)
                )

    return found


# ============================================================
# INSPECT MRI FILES
# ============================================================

records = []

print("\n" + "=" * 60)
print("SEARCHING RECURSIVELY FOR MRI FILES")
print("=" * 60)

for _, row in df.iterrows():

    subject_id = row["Subject_ID"]
    mri_id = row["MRI_ID"]
    split = row["Split"]
    class_name = row["Class"]
    folder = row["MRI_Path"]

    image_files = find_mri_files(folder)

    # --------------------------------------------------------
    # NO FILE FOUND
    # --------------------------------------------------------

    if len(image_files) == 0:

        print(f"[MISSING] {mri_id}")

        records.append({
            "Subject_ID": subject_id,
            "MRI_ID": mri_id,
            "Split": split,
            "Class": class_name,
            "Image_File": "",
            "Num_Image_Files": 0,
            "Shape": "",
            "Voxel_Size": "",
            "Orientation": "",
            "Status": "MISSING"
        })

        continue

    # --------------------------------------------------------
    # FOUND FILES
    # --------------------------------------------------------

    print(
        f"[FOUND] {mri_id} -> "
        f"{len(image_files)} image file(s)"
    )

    # Print first few paths so we can see OASIS structure
    for path in image_files[:3]:
        print("       ", path)

    # --------------------------------------------------------
    # TRY LOADING FIRST IMAGE
    # --------------------------------------------------------

    image_file = image_files[0]

    try:

        img = nib.load(image_file)

        shape = img.shape
        zooms = img.header.get_zooms()

        orientation = "".join(
            nib.aff2axcodes(img.affine)
        )

        records.append({
            "Subject_ID": subject_id,
            "MRI_ID": mri_id,
            "Split": split,
            "Class": class_name,
            "Image_File": image_file,
            "Num_Image_Files": len(image_files),
            "Shape": str(shape),
            "Voxel_Size": str(zooms),
            "Orientation": orientation,
            "Status": "OK"
        })

    except Exception as e:

        print(
            f"[ERROR] {mri_id}: {e}"
        )

        records.append({
            "Subject_ID": subject_id,
            "MRI_ID": mri_id,
            "Split": split,
            "Class": class_name,
            "Image_File": image_file,
            "Num_Image_Files": len(image_files),
            "Shape": "",
            "Voxel_Size": "",
            "Orientation": "",
            "Status": "ERROR"
        })


# ============================================================
# CREATE RESULTS
# ============================================================

result = pd.DataFrame(records)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("GEOMETRY SUMMARY")
print("=" * 60)

print(
    result["Status"].value_counts()
)


print("\n" + "=" * 60)
print("SHAPE DISTRIBUTION")
print("=" * 60)

print(
    result[
        result["Status"] == "OK"
    ]["Shape"].value_counts()
)


print("\n" + "=" * 60)
print("VOXEL SIZE DISTRIBUTION")
print("=" * 60)

print(
    result[
        result["Status"] == "OK"
    ]["Voxel_Size"].value_counts()
)


print("\n" + "=" * 60)
print("ORIENTATION DISTRIBUTION")
print("=" * 60)

print(
    result[
        result["Status"] == "OK"
    ]["Orientation"].value_counts()
)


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