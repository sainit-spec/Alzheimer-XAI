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
    r"\data\metadata\OASIS_mpr_n4_audit.csv"
)


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv(CSV_FILE)

df = df[
    df["Split"].isin(["train", "val", "test"])
].copy()

print("=" * 60)
print("INSPECTING OASIS MPR_N4 FILES")
print("=" * 60)

print("Labelled sessions:", len(df))


# ============================================================
# FIND MPR_N4
# ============================================================

records = []

for _, row in df.iterrows():

    folder = row["MRI_Path"]

    n4_files = []

    for root, dirs, files in os.walk(folder):

        for file in files:

            if (
                "mpr_n4" in file.lower()
                and file.lower().endswith(".img")
            ):
                n4_files.append(
                    os.path.join(root, file)
                )

    if len(n4_files) == 0:

        print(
            "[MISSING]",
            row["MRI_ID"]
        )

        continue

    # We expect exactly one
    image_file = sorted(n4_files)[0]

    try:

        img = nib.load(
            image_file,
            mmap=True
        )

        records.append({

            "Subject_ID": row["Subject_ID"],
            "MRI_ID": row["MRI_ID"],
            "Split": row["Split"],
            "Class": row["Class"],

            "Image_File": image_file,

            "Shape": str(img.shape),

            "Voxel_Size": str(
                img.header.get_zooms()
            ),

            "Orientation": "".join(
                nib.aff2axcodes(img.affine)
            ),

            "Datatype": str(
                img.header.get_data_dtype()
            ),

            "Files_Found": len(n4_files),

            "Status": "OK"

        })

    except Exception as e:

        print(
            "[ERROR]",
            row["MRI_ID"],
            e
        )


# ============================================================
# RESULTS
# ============================================================

result = pd.DataFrame(records)

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

print(
    "MPR_N4 files found:",
    len(result)
)

print(
    "Expected:",
    len(df)
)

print("\nStatus:")
print(
    result["Status"].value_counts()
)


print("\nShape:")
print(
    result["Shape"].value_counts()
)


print("\nVoxel size:")
print(
    result["Voxel_Size"].value_counts()
)


print("\nOrientation:")
print(
    result["Orientation"].value_counts()
)


print("\nDatatype:")
print(
    result["Datatype"].value_counts()
)


print("\nFiles found per session:")
print(
    result["Files_Found"].value_counts()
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