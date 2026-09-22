import pandas as pd

FILE = (
    r"C:\Users\Owner\Desktop\Alzheimer-XAI"
    r"\data\metadata\OASIS_mpr_audit.csv"
)

df = pd.read_csv(FILE)

print("=" * 70)
print("TOTAL ROWS")
print("=" * 70)
print(len(df))

print("\n" + "=" * 70)
print("SHAPES")
print("=" * 70)
print(df["Shape"].value_counts(dropna=False).to_string())

print("\n" + "=" * 70)
print("DATATYPES")
print("=" * 70)
print(df["Datatype"].value_counts(dropna=False).to_string())

print("\n" + "=" * 70)
print("MPR NUMBERS")
print("=" * 70)
print(df["MPR_Number"].value_counts(dropna=False).sort_index().to_string())

print("\n" + "=" * 70)
print("EXAMPLE FILE FOR EACH MPR")
print("=" * 70)

for mpr in sorted(df["MPR_Number"].dropna().unique()):
    rows = df[df["MPR_Number"] == mpr]

    print(f"\nMPR-{int(mpr)}")
    print(rows[["MRI_ID", "Filename", "Shape", "Voxel_Size", "Datatype"]]
          .head(3)
          .to_string(index=False))

print("\n" + "=" * 70)
print("CHECK FOR 256x256x160")
print("=" * 70)

special = df[
    df["Shape"].astype(str).str.contains("256, 256, 160", regex=False)
]

print("Number of 256x256x160 files:", len(special))

if len(special) > 0:
    print(
        special[
            ["MRI_ID", "MPR_Number", "Filename", "Shape", "Datatype"]
        ].head(20).to_string(index=False)
    )