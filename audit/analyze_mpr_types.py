import pandas as pd


# ============================================================
# PATH
# ============================================================

AUDIT_FILE = (
    r"C:\Users\Owner\Desktop\Alzheimer-XAI"
    r"\data\metadata\OASIS_mpr_audit.csv"
)


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(AUDIT_FILE)

df = df[
    df["Status"] == "OK"
].copy()


# ============================================================
# MPR vs SHAPE
# ============================================================

print("=" * 70)
print("MPR NUMBER vs SHAPE")
print("=" * 70)

table = pd.crosstab(
    df["MPR_Number"],
    df["Shape"]
)

print(table)


# ============================================================
# MPR vs VOXEL SIZE
# ============================================================

print("\n" + "=" * 70)
print("MPR NUMBER vs VOXEL SIZE")
print("=" * 70)

table = pd.crosstab(
    df["MPR_Number"],
    df["Voxel_Size"]
)

print(table)


# ============================================================
# MPR vs DATATYPE
# ============================================================

print("\n" + "=" * 70)
print("MPR NUMBER vs DATATYPE")
print("=" * 70)

table = pd.crosstab(
    df["MPR_Number"],
    df["Datatype"]
)

print(table)


# ============================================================
# DETAILED SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("DETAILED MPR SUMMARY")
print("=" * 70)

summary = (
    df.groupby("MPR_Number")
    .agg(
        Files=("MPR_Number", "size"),
        Shapes=("Shape", "nunique"),
        Voxel_Sizes=("Voxel_Size", "nunique"),
        Orientations=("Orientation", "unique"),
        Datatypes=("Datatype", "unique")
    )
)

print(summary.to_string())


# ============================================================
# SAVE
# ============================================================

OUTPUT_FILE = (
    r"C:\Users\Owner\Desktop\Alzheimer-XAI"
    r"\data\metadata\OASIS_mpr_types_summary.csv"
)

summary.to_csv(OUTPUT_FILE)

print("\n" + "=" * 70)
print("SAVED")
print("=" * 70)

print(OUTPUT_FILE)