import ast
import sys
import time
import json
from pathlib import Path
from config import get_llm
from state import AgentState

IMPORT_TO_PYPI = {
    "sklearn": "scikit-learn",
    "cv2": "opencv-python-headless",
    "PIL": "pillow",
    "yaml": "pyyaml",
    "safetensors": "safetensors",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "optuna": "optuna",
    "timm": "timm",
    "transformers": "transformers",
    "datasets": "datasets",
    "pytorch_tabnet": "pytorch-tabnet",
    "joblib": "joblib",
    "segmentation_models_pytorch": "segmentation-models-pytorch",
    "albumentations": "albumentations",
}

BUILTIN_OR_COLAB = set(sys.stdlib_module_names) | {
    "google", "numpy", "pandas", "matplotlib", "seaborn", "scipy",
    "torch", "torchvision", "torchaudio",
}


def _extract_text(content) -> str:
    """Safely extracts text from either a plain string or a Gemini content-block list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return str(content) if content else ""


def inject_auto_dependency_header(code: str) -> str:
    """Scans generated Python code for imports and prepends a Colab pip installer."""
    detected_pypi_pkgs = {"safetensors", "joblib", "scikit-learn"}

    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod not in BUILTIN_OR_COLAB:
                        detected_pypi_pkgs.add(IMPORT_TO_PYPI.get(root_mod, root_mod))
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                if root_mod not in BUILTIN_OR_COLAB:
                    detected_pypi_pkgs.add(IMPORT_TO_PYPI.get(root_mod, root_mod))
    except SyntaxError:
        pass

    pkg_list_str = repr(sorted(detected_pypi_pkgs))

    bootstrap_header = (
        "# === AUTO-GENERATED COLAB DEPENDENCY BOOTSTRAPPER ===\n"
        "import sys, subprocess, importlib\n"
        f"_REQUIRED_PKGS = {pkg_list_str}\n"
        "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade-strategy', 'only-if-needed'] + _REQUIRED_PKGS)\n"
        "importlib.invalidate_caches()\n"
        "# ====================================================\n\n"
    )
    return bootstrap_header + code


async def code_generator_node(state: AgentState) -> dict:
    t0 = time.time()
    print("\n" + "─" * 70, flush=True)
    print("[Agent 3: ML Engineer] Starting async code synthesis...", flush=True)
    llm = get_llm(temperature=0.1)

    chosen = next(
        (p for p in state["proposals"] if p["option_id"] == state["user_choice"]),
        state["proposals"][0],
    )
    print(
        f"[Agent 3: ML Engineer] Target Model : {chosen['name']} ({chosen['category']} on {chosen['accelerator']})",
        flush=True,
    )

    compact_profile = {
        k: v for k, v in state["dataset_profile"].items() if k != "sample_rows"
    }
    modality = state["dataset_profile"].get("modality", "tabular")

    modality = state["dataset_profile"].get("modality", "tabular")
    task_type = state.get("task_type", "")

    if modality == "image" and task_type == "image_segmentation":
        train_prompt = f"""
        You are a Senior Computer Vision Engineer. Write a single, self-contained PyTorch semantic segmentation script that executes headless on a Google Colab T4 GPU via `colab exec`.

        Chosen Architecture: {json.dumps(chosen)}
        User Hyperparameter Overrides: {state.get('user_feedback', 'Use optimal defaults')}
        Task Type: {task_type}
        Dataset Profile: {json.dumps(compact_profile)}

        CRITICAL EXECUTION RULES FOR HEADLESS GOOGLE COLAB (IMAGE SEGMENTATION):
        1. Dataset Extraction & Pairing:
           - The archive is at `/content/dataset.zip`. Extract it to `/content/dataset` ONLY if `/content/dataset` does not already exist.
           - Use the exact relative paths from `directory_structure` (`train_images_dir`, `train_masks_dir`, `test_images_dir`, `test_masks_dir`, or split `root_images_dir`/`root_masks_dir` 80/20).
           - Pair each image with its mask by **filename stem** (`Path(f).stem`), because images and masks may have different extensions (e.g., `.jpg` vs `.png`).
           - Resize images to 256x256 (RGB, bilinear + ImageNet normalization) and masks to 256x256 using **NEAREST** interpolation (grayscale `'L'`).
           - If `segmentation_type == 'binary'`, binarize masks cleanly with `(mask > 127).astype(np.float32)` and shape `(1, H, W)`.
        2. Model & Training on GPU:
           - Use `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`.
           - Build the chosen segmentation model ({chosen['name']}) using `segmentation_models_pytorch` (e.g., `smp.Unet`, `smp.UnetPlusPlus`, `smp.DeepLabV3Plus`, `smp.FPN` with a pretrained encoder like `resnet34` or `mit_b0`) or `torchvision.models.segmentation`.
           - For binary segmentation, use `BCEWithLogitsLoss() + DiceLoss` and compute Validation **Dice Score** every epoch.
           - Train for 8–10 epochs with `AdamW` and AMP (`torch.amp.autocast('cuda')`).
           - Pass `flush=True` to EVERY `print(...)` call, printing batch progress every 50 batches and full epoch metrics.
        3. Checkpointing & Artifact Export:
           - Create `/content/artifacts` (`os.makedirs('/content/artifacts', exist_ok=True)`).
           - Whenever validation Dice improves, save CPU contiguous `state_dict` to `/content/artifacts/model_weights.safetensors` using `safetensors.torch.save_file()` and save config (`model_name`, `encoder_name`, `img_size`, `segmentation_type`, `num_classes`, `best_val_dice`) to `/content/artifacts/config.json`.
           - Print `FINAL_VAL_METRIC: dice=<best_dice:.4f>` and `TRAINING_STATUS: SUCCESS` at the end.

        Return ONLY valid raw Python code. Do NOT wrap in ```python markdown blocks.
        """
    elif modality == "image":
        train_prompt = f"""
        You are a Senior Computer Vision Engineer. Write a single, self-contained PyTorch script that executes headless on a Google Colab T4 GPU via `colab exec`.

        Chosen Architecture: {json.dumps(chosen)}
        User Hyperparameter Overrides: {state.get('user_feedback', 'Use optimal defaults')}
        Task Type: {state['task_type']}
        Dataset Profile: {json.dumps(compact_profile)}

        CRITICAL EXECUTION RULES FOR HEADLESS GOOGLE COLAB (IMAGE CLASSIFICATION):
        1. Dataset Extraction & Loading:
           - The dataset archive is already uploaded at `/content/dataset.zip`.
           - Extract it cleanly with `zipfile.ZipFile('/content/dataset.zip').extractall('/content/dataset')`.
           - Use the exact relative paths from `directory_structure` inside `/content/dataset/` with `torchvision.datasets.ImageFolder`.
           - If only `train_dir` exists (or `root_class_dir`), split it 80/20 into train/val. If `test_dir` exists, use it for validation.
           - Resize images to 224x224, convert to RGB, and apply ImageNet normalization.
        2. Model Training on GPU:
           - Use `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`.
           - Implement or load the chosen vision architecture ({chosen['name']}, e.g. via `torchvision.models` or `timm` with pretrained weights) and replace the classification head for `{compact_profile['num_classes']}` classes.
           - Train for 5–10 epochs with AdamW and CrossEntropyLoss.
           - Print validation accuracy clearly using: `FINAL_VAL_METRIC: accuracy=<value>`
        3. Weight Serialization & Export:
           - Create `/content/artifacts` (`os.makedirs('/content/artifacts', exist_ok=True)`).
           - Save PyTorch `state_dict` to `/content/artifacts/model_weights.safetensors` using `safetensors.torch.save_file()`.
           - Save class names and model config to `/content/artifacts/config.json`.
           - Print `TRAINING_STATUS: SUCCESS` on the very last line.

        Return ONLY valid raw Python code. Do NOT wrap in ```python markdown blocks.
        """
    else:
        train_prompt = f"""
        You are a Senior ML Engineer. Write a single, self-contained Python script that will execute headless on a Google Colab VM via `colab exec`.

        Chosen Architecture: {json.dumps(chosen)}
        User Hyperparameter Overrides: {state.get('user_feedback', 'Use optimal defaults')}
        Task Type: {state['task_type']}
        Target Column: {state['target_column']}
        Dataset Schema: {json.dumps(compact_profile)}

        CRITICAL EXECUTION RULES FOR HEADLESS GOOGLE COLAB:
        1. Dataset Loading:
        - The dataset is already uploaded at `/content/dataset.csv`.
        - Load it directly with `import pandas as pd; df = pd.read_csv('/content/dataset.csv')`.
        - Do NOT use `google.colab.drive` or `google.colab.files` (no interactive browser popups).
        2. Preprocessing:
        - Handle missing values (`SimpleImputer`) and categorical features (`OneHotEncoder(handle_unknown='ignore', sparse_output=False)` or `OrdinalEncoder`).
        - Split into train and validation sets (80/20).
        3. Model Training & Metrics:
        - Train the model according to the chosen architecture ({chosen['name']}).
        - Print validation metrics clearly using the exact prefix: `FINAL_VAL_METRIC: <metric_name>=<value>`
        4. Weight Serialization & Export:
        - Create `/content/artifacts` directory (`import os; os.makedirs('/content/artifacts', exist_ok=True)`).
        - If category == 'ML': Save the entire Scikit-Learn Pipeline (preprocessor + estimator) to `/content/artifacts/model_weights.joblib` using `joblib.dump()`.
        - If category == 'DL': Save PyTorch `state_dict` to `/content/artifacts/model_weights.safetensors` using `safetensors.torch.save_file()` and save preprocessing/architecture metadata to `/content/artifacts/config.json`.
        - Print `TRAINING_STATUS: SUCCESS` on the very last line.

        Return ONLY valid raw Python code. Do NOT wrap in ```python markdown blocks.
        """

    print("[Agent 3: ML Engineer] Streaming generated Colab script (`train.py`)...", flush=True)
    print("┌─── LIVE CODE STREAM (train.py) " + "─" * 37, flush=True)

    train_chunks = []
    try:
        async for chunk in llm.astream(train_prompt):
            token = _extract_text(chunk.content)
            if token:
                sys.stdout.write(token)
                sys.stdout.flush()
                train_chunks.append(token)
    except Exception as e:
        print(f"\n[!] Streaming error ({e}), falling back to ainvoke()...", flush=True)
        resp = await llm.ainvoke(train_prompt)
        txt = _extract_text(resp.content)
        train_chunks.append(txt)
        print(txt, flush=True)

    print("\n└─── END OF CODE STREAM " + "─" * 46, flush=True)

    raw_train_code = "".join(train_chunks).replace("```python", "").replace("```", "").strip()
    clean_train_code = inject_auto_dependency_header(raw_train_code)

    workspace_dir = Path("./workspace")
    workspace_dir.mkdir(exist_ok=True)
    draft_path = workspace_dir / "train.py"
    draft_path.write_text(clean_train_code, encoding="utf-8")
    print(
        f"[Agent 3: ML Engineer] Saved {len(clean_train_code.splitlines())} lines -> {draft_path.resolve()}",
        flush=True,
    )

    # Generate standalone local predict.py
    print("[Agent 3: ML Engineer] Generating standalone local inference script (`predict.py`)...", flush=True)
    weight_filename = (
        "model_weights.safetensors"
        if chosen.get("category") == "DL"
        else "model_weights.joblib"
    )
    predict_prompt = f"""
    Write a clean, standalone Python inference script (`predict.py`) that runs locally on Windows.
    Requirements:
    1. Locate the weights file next to this script using `from pathlib import Path; WEIGHTS_PATH = Path(__file__).resolve().parent / "{weight_filename}"`.
    2. Load the model/pipeline from `WEIGHTS_PATH` (do NOT reference `/content/artifacts/...`).
    3. Build a 1-row sample pandas DataFrame matching the feature columns of this dataset schema: {json.dumps(compact_profile)} (excluding target column `{state['target_column']}`).
    4. Run inference on that sample row and print the prediction clearly.

    Return ONLY raw Python code without markdown backticks.

    Training Script Reference:
    {raw_train_code[:3500]}
    """
    predict_resp = await llm.ainvoke(predict_prompt)
    clean_predict_code = _extract_text(predict_resp.content).replace("```python", "").replace("```", "").strip()
    (workspace_dir / "predict.py").write_text(clean_predict_code, encoding="utf-8")

    print(f"[Agent 3: ML Engineer] Finished in {time.time() - t0:.1f}s!", flush=True)

    return {
        "training_code": clean_train_code,
        "inference_code": clean_predict_code,
    }