import os
import re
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
    r"\data\metadata\OASIS_sbj111_audit.csv"
)

# ============================================================
# LOAD LABELLED SESSIONS
# ============================================================

df = pd.read_csv(SPLIT_CSV)

labelled = df[
    df["Split"].isin(["train", "val", "test"])
].copy()

print("=" * 70)
print("AUDITING STRUCTURAL SBJ_111 MRI FILES")
print("=" * 70)

print(f"Labelled sessions: {len(labelled)}")

results = []

# ============================================================
# SEARCH
# ============================================================

for _, row in labelled.iterrows():

    mri_id = row["MRI_ID"]

    session_folder = None

    # Find session folder
    for root, dirs, files in os.walk(MRI_ROOT):

        if os.path.basename(root) == mri_id:

            session_folder = root
            break

    if session_folder is None:

        print(f"[FOLDER MISSING] {mri_id}")

        results.append({
            "MRI_ID": mri_id,
            "Status": "FOLDER_MISSING"
        })

        continue

    # --------------------------------------------------------
    # Find structural SBJ_111 files
    # --------------------------------------------------------

    candidates = []

    for root, dirs, files in os.walk(session_folder):

        for filename in files:

            lower = filename.lower()

            # Must be .img
            if not lower.endswith(".img"):
                continue

            # Must contain mpr_n<number>
            if not re.search(r"mpr_n\d+", lower):
                continue

            # Must be the anatomical SBJ_111 file
            if "anon_sbj_111.img" not in lower:
                continue

            candidates.append(
                os.path.join(root, filename)
            )

    # --------------------------------------------------------
    # No candidate
    # --------------------------------------------------------

    if len(candidates) == 0:

        print(
            f"[NO SBJ_111] {mri_id}"
        )

        results.append({
            "MRI_ID": mri_id,
            "Status": "NO_CANDIDATE"
        })

        continue

    # --------------------------------------------------------
    # Multiple candidates
    # --------------------------------------------------------

    if len(candidates) > 1:

        print()
        print(
            f"[MULTIPLE SBJ_111] {mri_id}"
        )

    # --------------------------------------------------------
    # Inspect candidates
    # --------------------------------------------------------

    for img_path in sorted(candidates):

        filename = os.path.basename(img_path)

        try:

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

            # Extract n number
            match = re.search(
                r"mpr_n(\d+)",
                filename.lower()
            )

            n_number = (
                int(match.group(1))
                if match
                else None
            )

            print()
            print(f"MRI_ID      : {mri_id}")
            print(f"File        : {filename}")
            print(f"MPR_N       : {n_number}")
            print(f"Shape       : {shape}")
            print(f"Voxel size  : {zooms}")
            print(f"Orientation : {orientation}")
            print(f"Datatype    : {dtype}")

            results.append({

                "MRI_ID": mri_id,

                "Filename": filename,

                "Full_Path": img_path,

                "MPR_N": n_number,

                "Shape": str(shape),

                "Voxel_Size": str(zooms),

                "Orientation": orientation,

                "Datatype": dtype,

                "Status": "OK"

            })

        except Exception as e:

            print(
                f"[ERROR] {filename}: {e}"
            )

            results.append({

                "MRI_ID": mri_id,

                "Filename": filename,

                "Full_Path": img_path,

                "MPR_N": None,

                "Shape": "ERROR",

                "Voxel_Size": "ERROR",

                "Orientation": "ERROR",

                "Datatype": "ERROR",

                "Status": "ERROR"

            })

# ============================================================
# SAVE
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT,
    index=False
)

# ============================================================
# SUMMARY
# ============================================================

found = results_df[
    results_df["Status"] == "OK"
]

if len(found) > 0:

    session_counts = (
        found
        .groupby("MRI_ID")
        .size()
    )

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(
        f"Sessions with SBJ_111: "
        f"{session_counts.shape[0]}"
    )

    print(
        f"Total SBJ_111 files: "
        f"{len(found)}"
    )

    print()
    print("MPR_N distribution:")

    print(
        found["MPR_N"]
        .value_counts()
        .sort_index()
    )

    print()
    print("Shape distribution:")

    print(
        found["Shape"]
        .value_counts()
    )

    print()
    print("Datatype distribution:")

    print(
        found["Datatype"]
        .value_counts()
    )

    print()
    print("Orientation distribution:")

    print(
        found["Orientation"]
        .value_counts()
    )

    # Check multiple candidates
    multiple = session_counts[
        session_counts > 1
    ]

    print()
    print(
        f"Sessions with multiple SBJ_111 files: "
        f"{len(multiple)}"
    )

else:

    print()
    print("No SBJ_111 files found.")

# ============================================================
# SAVE MESSAGE
# ============================================================

print()
print("=" * 70)
print("AUDIT COMPLETE")
print("=" * 70)

print("Saved:")
print(OUTPUT)