# scripts/08_investigate_missing_mpr_n4.py

import os
import pandas as pd
import nibabel as nib

# ============================================================
# PATHS
# ============================================================

SPLIT_CSV = (
    r"C:\Users\Owner\Desktop\Alzheimer-XAI"
    r"\data\metadata\OASIS_subject_split.csv"
)

MRI_ROOT = r"D:\oasis\extracted"

OUTPUT = (
    r"C:\Users\Owner\Desktop\Alzheimer-XAI"
    r"\data\metadata\OASIS_missing_mpr_n4_investigation.csv"
)

# ============================================================
# LOAD SUBJECT SPLIT
# ============================================================

split_df = pd.read_csv(SPLIT_CSV)

# Keep only labelled train / validation / test records
labelled = split_df[
    split_df["Split"].isin(["train", "val", "test"])
].copy()

print("=" * 70)
print("INVESTIGATING SESSIONS WITHOUT MPR_N4")
print("=" * 70)

print(f"Labelled MRI sessions: {len(labelled)}")

# ============================================================
# RESULTS
# ============================================================

results = []

# ============================================================
# CHECK EACH LABELLED MRI SESSION
# ============================================================

for _, row in labelled.iterrows():

    # IMPORTANT:
    # The CSV uses MRI_ID, not Session_ID
    session_id = row["MRI_ID"]

    session_folder = None

    # --------------------------------------------------------
    # Find the MRI session folder
    # --------------------------------------------------------

    for root, dirs, files in os.walk(MRI_ROOT):

        if os.path.basename(root) == session_id:

            session_folder = root
            break

    # --------------------------------------------------------
    # Session folder not found
    # --------------------------------------------------------

    if session_folder is None:

        print(
            f"[SESSION FOLDER MISSING] {session_id}"
        )

        continue

    # --------------------------------------------------------
    # Find all .img files recursively
    # --------------------------------------------------------

    img_files = []

    for root, dirs, files in os.walk(session_folder):

        for file in files:

            if file.lower().endswith(".img"):

                img_files.append(
                    os.path.join(root, file)
                )

    # --------------------------------------------------------
    # Check whether MPR_N4 exists
    # --------------------------------------------------------

    n4_files = [
        f
        for f in img_files
        if "mpr_n4" in os.path.basename(f).lower()
    ]

    # If MPR_N4 exists, skip this session
    if n4_files:
        continue

    # ========================================================
    # MPR_N4 MISSING
    # ========================================================

    print()
    print("-" * 70)
    print(f"MISSING MPR_N4: {session_id}")
    print("-" * 70)

    # --------------------------------------------------------
    # Inspect every available IMG file
    # --------------------------------------------------------

    for img_path in sorted(img_files):

        filename = os.path.basename(img_path)

        try:

            # Load header only
            img = nib.load(
                img_path,
                mmap=True
            )

            shape = img.shape

            zooms = img.header.get_zooms()

            orientation = "".join(
                nib.aff2axcodes(img.affine)
            )

            dtype = str(
                img.get_data_dtype()
            )

            # ------------------------------------------------
            # Print information
            # ------------------------------------------------

            print()
            print(f"File: {filename}")
            print(f"    Shape       : {shape}")
            print(f"    Voxel size  : {zooms}")
            print(f"    Orientation : {orientation}")
            print(f"    Datatype    : {dtype}")

            # ------------------------------------------------
            # Save result
            # ------------------------------------------------

            results.append({

                "MRI_ID": session_id,

                "Filename": filename,

                "Full_Path": img_path,

                "Shape": str(shape),

                "Voxel_Size": str(zooms),

                "Orientation": orientation,

                "Datatype": dtype

            })

        except Exception as e:

            print()
            print(f"File: {filename}")
            print(f"    ERROR: {e}")

            results.append({

                "MRI_ID": session_id,

                "Filename": filename,

                "Full_Path": img_path,

                "Shape": "ERROR",

                "Voxel_Size": "ERROR",

                "Orientation": "ERROR",

                "Datatype": "ERROR"

            })

# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT,
    index=False
)

# ============================================================
# SUMMARY
# ============================================================

if len(results_df) > 0:

    missing_sessions = results_df[
        "MRI_ID"
    ].nunique()

else:

    missing_sessions = 0

print()
print("=" * 70)
print("INVESTIGATION COMPLETE")
print("=" * 70)

print(
    f"Sessions without MPR_N4: {missing_sessions}"
)

print(
    f"Alternative IMG files found: {len(results_df)}"
)

print()
print("Saved:")
print(OUTPUT)