
from pathlib import Path
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "metadata"
    / "OASIS_subject_split.csv"
)

# Class encoding
CLASS_TO_LABEL = {
    "CN": 0,
    "MCI": 1,
    "AD": 2
}

LABEL_TO_CLASS = {
    0: "CN",
    1: "MCI",
    2: "AD"
}


def load_metadata():
    """Load and validate the OASIS subject-level split metadata."""

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    df = pd.read_csv(METADATA_PATH)

    required_columns = [
        "Subject_ID",
        "MRI_ID",
        "MRI_Path",
        "Class",
        "Split"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Keep only labelled MRI sessions
    df = df[df["Class"].isin(CLASS_TO_LABEL)].copy()

    # Convert class names into numeric labels
    df["Label"] = df["Class"].map(CLASS_TO_LABEL)

    # Validate split names
    valid_splits = {"train", "val", "test"}

    invalid_splits = set(df["Split"].dropna()) - valid_splits

    if invalid_splits:
        raise ValueError(
            f"Invalid split values: {invalid_splits}"
        )

    if df[["Subject_ID", "MRI_ID", "Split"]].isnull().any().any():
        raise ValueError("Missing subject, MRI ID or split values.")

    # Ensure each MRI session occurs only once
    if df["MRI_ID"].duplicated().any():
        raise ValueError("Duplicate MRI_ID values found.")

    # Ensure subjects do not appear across different splits
    subject_split_counts = df.groupby("Subject_ID")["Split"].nunique()

    if (subject_split_counts > 1).any():
        raise ValueError("Subject-level data leakage detected!")

    return df.reset_index(drop=True)


def get_split_data(df, split_name):
    """Return metadata belonging to one split."""

    if split_name not in {"train", "val", "test"}:
        raise ValueError(
            "split_name must be train, val or test."
        )

    return df[df["Split"] == split_name].reset_index(drop=True)


def print_dataset_summary(df):
    """Display dataset and class distribution."""

    print("\n========== OASIS DATASET SUMMARY ==========")

    print(f"Total labelled MRI sessions: {len(df)}")
    print(f"Unique subjects: {df['Subject_ID'].nunique()}")

    for split_name in ["train", "val", "test"]:
        split_df = get_split_data(df, split_name)

        print(f"\n{split_name.upper()} SET")
        print(f"Total sessions: {len(split_df)}")

        print(
            split_df["Class"]
            .value_counts()
            .reindex(["CN", "MCI", "AD"], fill_value=0)
        )

    print("\nClass mapping:")
    for class_name, label in CLASS_TO_LABEL.items():
        print(f"{label} = {class_name}")

    print("\nMetadata validation successful!")


if __name__ == "__main__":
    metadata = load_metadata()
    print_dataset_summary(metadata)
