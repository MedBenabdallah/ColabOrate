import shutil
import stat
import zipfile
from collections import Counter
from pathlib import Path, PureWindowsPath
from typing import Literal
import pandas as pd
from pydantic import BaseModel, Field
from config import get_llm
from state import AgentState

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
TABULAR_EXTS = {".csv", ".tsv", ".data", ".txt"}


class InferredDatasetSchema(BaseModel):
    has_header: bool = Field(description="True if the first line contains column names, False otherwise.")
    column_names: list[str] = Field(description="Clean snake_case column names matching the exact number of columns.")
    target_column: str = Field(description="The most likely target/label column to predict.")
    task_type: Literal["classification", "regression", "recommendation"] = Field(
        description="The ML task type: 'classification', 'regression', or 'recommendation'."
    )
    reasoning: str = Field(description="One-sentence explanation of why this target and task were chosen.")


def _detect_delimiter(sample_lines: list[str]) -> str:
    for sep in ["\t", ",", "|", ";"]:
        counts = [line.count(sep) for line in sample_lines if line.strip()]
        if counts and min(counts) > 0 and len(set(counts)) == 1:
            return sep
    return ","


IMAGE_DIR_NAMES = {"images", "image", "imgs", "img", "x", "inputs", "scans"}
MASK_DIR_NAMES = {"masks", "mask", "labels", "label", "annotations", "gt", "ground_truth", "y", "targets"}


def _inspect_masks(mask_files: list[Path], sample_size: int = 20) -> dict:
    """Samples mask images to determine whether segmentation is binary or multi-class."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return {"segmentation_type": "binary", "num_classes": 1, "unique_mask_values": [0, 255]}

    unique_vals = set()
    near_binary_ratios = []

    for mf in mask_files[:sample_size]:
        arr = np.array(Image.open(mf).convert("L"))
        vals = np.unique(arr)
        unique_vals.update(int(v) for v in vals[:30])
        near_binary_ratios.append(float(np.mean((arr <= 15) | (arr >= 240))))

    sorted_vals = sorted(unique_vals)
    # Binary if strictly 2 values (e.g., 0/1 or 0/255) OR >95% pixels are near 0/255 (antialiased/compressed binary masks)
    if len(sorted_vals) <= 2 or (near_binary_ratios and sum(near_binary_ratios) / len(near_binary_ratios) > 0.95):
        return {
            "segmentation_type": "binary",
            "num_classes": 1,
            "unique_mask_values": sorted_vals[:10],
        }

    return {
        "segmentation_type": "multiclass",
        "num_classes": len(sorted_vals),
        "unique_mask_values": sorted_vals[:20],
    }


def _profile_image_directory(root_dir: Path, source_zip: Path) -> dict:
    """Inspects an extracted image dataset folder and detects classification vs. segmentation."""
    image_files = [
        f for f in root_dir.rglob("*")
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS and "__MACOSX" not in f.parts
    ]

    parent_names = {f.parent.name.lower() for f in image_files}
    has_img_dir = bool(parent_names & IMAGE_DIR_NAMES)
    has_mask_dir = bool(parent_names & MASK_DIR_NAMES)
    is_segmentation = has_img_dir and has_mask_dir and parent_names.issubset(IMAGE_DIR_NAMES | MASK_DIR_NAMES)

    # --- BRANCH A: IMAGE SEGMENTATION ---
    if is_segmentation:
        split_dirs = {}
        img_list, mask_list = [], []

        for f in image_files:
            role = "images" if f.parent.name.lower() in IMAGE_DIR_NAMES else "masks"
            if role == "images":
                img_list.append(f)
            else:
                mask_list.append(f)

            gp_name = f.parent.parent.name.lower()
            rel_dir = f.parent.relative_to(root_dir).as_posix()
            if gp_name in {"train", "training"}:
                split_dirs[f"train_{role}_dir"] = rel_dir
            elif gp_name in {"val", "valid", "validation"}:
                split_dirs[f"val_{role}_dir"] = rel_dir
            elif gp_name in {"test", "testing"}:
                split_dirs[f"test_{role}_dir"] = rel_dir
            else:
                split_dirs[f"root_{role}_dir"] = rel_dir

        mask_info = _inspect_masks(mask_list)
        image_exts = sorted({f.suffix.lower() for f in img_list})
        mask_exts = sorted({f.suffix.lower() for f in mask_list})

        profile = {
            "modality": "image",
            "source_file": source_zip.name,
            "total_images": len(img_list),
            "total_masks": len(mask_list),
            "segmentation_type": mask_info["segmentation_type"],
            "num_classes": mask_info["num_classes"],
            "unique_mask_values": mask_info["unique_mask_values"],
            "image_extensions": image_exts,
            "mask_extensions": mask_exts,
            "directory_structure": split_dirs,
        }

        print(
            f"[Agent 1: Data Profiler] Modality       : IMAGE SEGMENTATION "
            f"({len(img_list)} images, {len(mask_list)} masks, {mask_info['segmentation_type']})",
            flush=True,
        )
        print(f"[Agent 1: Data Profiler] Mask Info      : {mask_info}", flush=True)
        print(f"[Agent 1: Data Profiler] Folder Layout  : {split_dirs}", flush=True)

        return {
            "dataset_path": str(source_zip.resolve()),
            "target_column": "segmentation_mask",
            "task_type": "image_segmentation",
            "dataset_profile": profile,
        }

    # --- BRANCH B: IMAGE CLASSIFICATION ---
    split_dirs = {}
    class_counts = Counter()

    for img in image_files:
        class_name = img.parent.name
        class_counts[class_name] += 1
        grandparent = img.parent.parent
        gp_name = grandparent.name.lower()
        if gp_name in {"train", "training"}:
            split_dirs["train_dir"] = grandparent.relative_to(root_dir).as_posix()
        elif gp_name in {"val", "valid", "validation"}:
            split_dirs["val_dir"] = grandparent.relative_to(root_dir).as_posix()
        elif gp_name in {"test", "testing"}:
            split_dirs["test_dir"] = grandparent.relative_to(root_dir).as_posix()

    if not split_dirs and image_files:
        split_dirs["root_class_dir"] = image_files[0].parent.parent.relative_to(root_dir).as_posix()

    classes = sorted(class_counts.keys())
    profile = {
        "modality": "image",
        "source_file": source_zip.name,
        "total_images": len(image_files),
        "num_classes": len(classes),
        "classes": classes,
        "class_distribution": dict(class_counts),
        "directory_structure": split_dirs,
    }

    print(f"[Agent 1: Data Profiler] Modality       : IMAGE CLASSIFICATION ({len(image_files)} images, {len(classes)} classes)", flush=True)
    print(f"[Agent 1: Data Profiler] Classes        : {classes}", flush=True)
    print(f"[Agent 1: Data Profiler] Folder Layout  : {split_dirs}", flush=True)

    return {
        "dataset_path": str(source_zip.resolve()),
        "target_column": "class_label",
        "task_type": "image_classification",
        "dataset_profile": profile,
    }


def data_profiler_node(state: AgentState) -> dict:
    raw_path = Path(state["dataset_path"])
    print(f"\n[Agent 1: Data Profiler] Analyzing local dataset: {raw_path}", flush=True)

    extract_dir = Path("./workspace/extracted_data")
    readme_text = ""

    # 1. Clean extraction folder so old datasets NEVER leak into the new run
    if raw_path.suffix.lower() == ".zip":
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(raw_path, "r") as zf:
            entries = zf.infolist()
            if sum(entry.file_size for entry in entries) > shutil.disk_usage(extract_dir).free:
                raise ValueError("The dataset archive is too large for the available disk space.")
            for entry in entries:
                path = PureWindowsPath(entry.filename)
                if path.anchor or ".." in path.parts or stat.S_ISLNK(entry.external_attr >> 16):
                    raise ValueError("The dataset archive contains an unsafe path or symbolic link.")
            zf.extractall(extract_dir, members=entries)

        all_files = [
            f for f in extract_dir.rglob("*")
            if f.is_file() and "__MACOSX" not in f.parts
        ]

        # Check if this archive is an IMAGE dataset first
        image_files = [f for f in all_files if f.suffix.lower() in IMAGE_EXTS]
        if len(image_files) >= 10:
            return _profile_image_directory(extract_dir, raw_path)

        # Otherwise treat as a tabular archive
        for f in all_files:
            if "readme" in f.name.lower():
                with f.open(encoding="latin-1", errors="ignore") as readme:
                    readme_text = readme.read(2000)
                break

        candidates = [
            f for f in all_files
            if f.suffix.lower() in TABULAR_EXTS
            and "readme" not in f.name.lower()
            and f.suffix.lower() not in {".base", ".test"}
        ]
        if not candidates:
            raise FileNotFoundError(f"No supported image or tabular files found inside {raw_path}")

        data_file = max(candidates, key=lambda f: f.stat().st_size)
        print(f"[Agent 1: Data Profiler] Extracted primary tabular file -> {data_file.name}", flush=True)
    else:
        data_file = raw_path

    # 2. Tabular profiling
    with open(data_file, "r", encoding="latin-1", errors="ignore") as f:
        sample_lines = [f.readline().rstrip("\r\n") for _ in range(10)]
    sample_lines = [line for line in sample_lines if line.strip()]

    if not sample_lines:
        raise ValueError("The dataset does not contain any tabular data.")

    sep = _detect_delimiter(sample_lines)
    num_cols = len(sample_lines[0].split(sep))

    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(InferredDatasetSchema)

    prompt = f"""
    Inspect this tabular dataset preview and determine its schema, target column, and ML task type.

    Filename: {data_file.name}
    Detected Delimiter: {repr(sep)}
    Number of Columns: {num_cols}

    First 10 raw lines:
    {chr(10).join(sample_lines)}

    README excerpt (if available):
    {readme_text or 'None'}
    """

    inferred: InferredDatasetSchema = structured_llm.invoke(prompt)

    if inferred.has_header:
        df = pd.read_csv(data_file, sep=sep, encoding="latin-1")
    else:
        df = pd.read_csv(data_file, sep=sep, header=None, names=inferred.column_names, encoding="latin-1")

    target_column = state.get("target_column") or inferred.target_column
    task_type = state.get("task_type") or inferred.task_type

    workspace_dir = Path("./workspace")
    workspace_dir.mkdir(exist_ok=True)
    prepared_csv = workspace_dir / "prepared_dataset.csv"
    df.to_csv(prepared_csv, index=False)

    profile = {
        "modality": "tabular",
        "source_file": data_file.name,
        "num_rows": int(df.shape[0]),
        "num_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(df[col].isna().sum()) for col in df.columns},
        "unique_counts": {col: int(df[col].nunique()) for col in df.columns},
        "sample_rows": df.head(5).to_dict(orient="records"),
    }

    print(f"[Agent 1: Data Profiler] Modality       : TABULAR ({df.shape[0]} rows x {df.shape[1]} cols)", flush=True)
    print(f"[Agent 1: Data Profiler] Detected Target: `{target_column}` | Task: `{task_type}`", flush=True)

    return {
        "dataset_path": str(prepared_csv.resolve()),
        "target_column": target_column,
        "task_type": task_type,
        "dataset_profile": profile,
    }