import json
import random
from pathlib import Path
import shutil

import pandas as pd


# Base paths
ROOT = Path("/home/cc/zs/HecBench_CUDA")
CSV_PATH = ROOT / "csv" / "roofline-data_with_grid_block_no_exeArgs.csv"
CONCAT_ROOT = ROOT / "dataset_pruning" / "concatenated_cuda_sources_from_src_12k"
CONCAT_DIR = CONCAT_ROOT / "tokens_leq_12k"
METADATA_PATH = CONCAT_ROOT / "concatenation_metadata.json"
OUT_PATH = ROOT / "csv" / "balanced_cuda_12k_seed42.csv"

# Destination for selected concatenated programs
SELECTED_DIR = ROOT / "dataset_pruning" / "balanced_concat_12k_seed42"
CB_DIR = SELECTED_DIR / "compute_bound"
BB_DIR = SELECTED_DIR / "bandwidth_bound"


def load_concat_programs() -> set:
    """
    Load the set of CUDA programs that have successful, within-limit concatenated sources.
    Prefers metadata; falls back to scanning tokens_leq_12k if metadata is not usable.
    """
    programs = set()

    # Use metadata if available
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)

        for entry in meta.get("programs", []):
            name = entry.get("name")
            status = entry.get("status")
            within = entry.get("within_token_limit", False)
            if name and status == "success" and within:
                programs.add(name)

    # Fallback: derive from filenames in tokens_leq_12k
    if not programs and CONCAT_DIR.exists():
        for p in CONCAT_DIR.glob("*_concatenated.cu"):
            base = p.name.replace("_concatenated.cu", "")
            programs.add(base)

    return programs


def main():
    # Load roofline-derived labels and metadata
    df = pd.read_csv(CSV_PATH)

    # Load programs with valid concatenated sources (12k limit)
    concat_programs = load_concat_programs()

    if not concat_programs:
        raise RuntimeError(
            f"No concatenated programs detected. "
            f"Check paths under: {CONCAT_ROOT}"
        )

    # Filter to CUDA targets that (a) have a concatenated file, (b) end with -cuda
    df = df[df["targetName"].isin(concat_programs)]
    df = df[df["targetName"].str.endswith("-cuda")]

    # Enforce one-sample-per-program (one kernel per target), deterministic via sorted order
    df = (
        df.sort_values(["targetName", "kernelName"])
          .drop_duplicates(subset="targetName", keep="first")
    )

    # Identify compute-bound and bandwidth-bound programs from the classification column
    is_cb = df["classification"].str.contains("Compute", case=False, na=False)
    is_bb = df["classification"].str.contains("Bandwidth", case=False, na=False)

    df_cb = df[is_cb].copy()
    df_bb = df[is_bb].copy()

    n_cb = len(df_cb)
    n_bb = len(df_bb)

    print(f"After 12k-limit + CUDA + one-per-program filtering: CB={n_cb}, BB={n_bb}")

    if n_cb == 0 or n_bb == 0:
        raise RuntimeError(
            f"Insufficient classes after filtering with 12k limit: CB={n_cb}, BB={n_bb}"
        )

    # Randomly undersample bandwidth-bound programs to match the number of compute-bound programs
    random.seed(42)
    selected_cb_targets = df_cb["targetName"].tolist()
    selected_bb_targets = random.sample(df_bb["targetName"].tolist(), n_cb)

    # Combine selected targets into the final balanced set
    selected_targets = set(selected_cb_targets) | set(selected_bb_targets)
    balanced = df[df["targetName"].isin(selected_targets)].copy()

    # Attach concatenated source file path for each program
    balanced["concat_path"] = balanced["targetName"].apply(
        lambda t: str(CONCAT_DIR / f"{t}_concatenated.cu")
    )

    # Sort by class and program name for stable downstream usage
    balanced = balanced.sort_values(["classification", "targetName"])

    # Persist balanced dataset CSV (does not modify the original roofline CSV)
    balanced.to_csv(OUT_PATH, index=False)

    # Prepare directories for copying selected concatenated programs
    CB_DIR.mkdir(parents=True, exist_ok=True)
    BB_DIR.mkdir(parents=True, exist_ok=True)

    # Copy selected concatenated sources into class-specific folders
    for _, row in balanced.iterrows():
        src_path = Path(row["concat_path"])
        if not src_path.is_file():
            # Silent skip if file unexpectedly missing
            continue

        label = str(row["classification"]).lower()
        if "compute" in label:
            dst_dir = CB_DIR
        elif "bandwidth" in label:
            dst_dir = BB_DIR
        else:
            # Ignore rows with unrecognized labels
            continue

        dst_path = dst_dir / src_path.name
        shutil.copy2(src_path, dst_path)

    print(
        f"Balanced dataset size: {len(balanced)} "
        f"(CB={n_cb}, BB={n_cb}, seed=42)"
    )
    print(f"Balanced CSV saved to: {OUT_PATH}")
    print(f"Selected concatenated programs copied under: {SELECTED_DIR}")


if __name__ == "__main__":
    main()
