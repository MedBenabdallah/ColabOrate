import json
from typing import Literal
from pydantic import Field
from config import get_llm
from state import AgentState, ArchitectureProposalList


class ArchitectDecision(ArchitectureProposalList):
    recommended_option_id: Literal["Option_A", "Option_B", "Option_C"] = Field(
        description="The single best option_id most suited to this dataset's modality, size, and task."
    )
    recommendation_reason: str = Field(
        description="Concise 1-2 sentence justification explaining why this option beats the other two for this specific dataset."
    )


def _get_tier_guidelines(task_type: str, modality: str) -> str:
    """Returns task-appropriate architecture tiers for Option_A, Option_B, and Option_C."""
    if task_type == "image_segmentation":
        return """
1. Option_A (Fast / Reliable Segmentation Baseline): Proven encoder-decoder CNN via `segmentation_models_pytorch` (e.g., `smp.Unet` with `resnet34` or `mobilenet_v2` encoder). Set category='DL', accelerator='T4_GPU', serialization_format='.safetensors'.
2. Option_B (High-Precision Multi-Scale CNN): Dense skip-connection or multi-scale context segmentation model via `segmentation_models_pytorch` (e.g., `smp.UnetPlusPlus` with `efficientnet-b3`/`resnet50` or `smp.DeepLabV3Plus` with `resnet50`). Set category='DL', accelerator='T4_GPU', serialization_format='.safetensors'.
3. Option_C (Transformer / SOTA Segmentation): Vision Transformer or hierarchical segmentation backbone via `segmentation_models_pytorch` (e.g., `smp.Segformer` with `mit_b2` or `smp.FPN`/`smp.Unet` with a `timm-convnext`/`swin` encoder). Set category='DL', accelerator='T4_GPU', serialization_format='.safetensors'.
"""

    if task_type == "image_classification" or modality == "image":
        return """
1. Option_A (Fast Lightweight Vision Baseline): Efficient pretrained CNN via `timm` or `torchvision` (e.g., MobileNetV3-Large, ResNet18, or EfficientNet-B0). Do NOT propose classical pixel-flattening RandomForest/XGBoost for image datasets. Set category='DL', accelerator='T4_GPU', serialization_format='.safetensors'.
2. Option_B (High-Accuracy Modern CNN): Strong pretrained convolutional backbone via `timm` or `torchvision` (e.g., ResNet50, ConvNeXt-Tiny, or EfficientNet-B3). Set category='DL', accelerator='T4_GPU', serialization_format='.safetensors'.
3. Option_C (Vision Transformer / SOTA): Pretrained attention-based vision model via `timm` (e.g., Swin Transformer `swin_tiny_patch4_window7_224` or ViT `vit_base_patch16_224`). Set category='DL', accelerator='T4_GPU', serialization_format='.safetensors'.
"""

    if modality == "text" or "nlp" in task_type:
        return """
1. Option_A (Classical NLP Baseline): TF-IDF + LogisticRegression / LinearSVC / LightGBM pipeline. Set category='ML', accelerator='CPU', serialization_format='.joblib'.
2. Option_B (Neural Sequence Model): PyTorch BiLSTM or 1D-CNN text classifier/regressor. Set category='DL', accelerator='T4_GPU', serialization_format='.safetensors'.
3. Option_C (Pretrained Transformer): Fine-tuned HuggingFace transformer (e.g., DistilBERT or DeBERTa-v3-small). Set category='DL', accelerator='T4_GPU', serialization_format='.safetensors'.
"""

    # Default: Tabular (classification, regression, recommendation)
    return """
1. Option_A (Classical ML / GBDT Baseline): Fast gradient boosted trees or ensemble (e.g., LightGBM, XGBoost, CatBoost, or RandomForest). Set category='ML', accelerator='CPU', serialization_format='.joblib'.
2. Option_B (Deep Learning Tabular Architecture): PyTorch neural network (e.g., Residual Tabular MLP with Entity Embeddings/BatchNorm/Dropout, or Neural Collaborative Filtering for recommendation). Set category='DL', accelerator='T4_GPU', serialization_format='.safetensors'.
3. Option_C (Tabular Transformer / SOTA DL): Attention-based tabular architecture (e.g., FT-Transformer or TabTransformer). Set category='DL', accelerator='T4_GPU', serialization_format='.safetensors'.
"""


def architect_node(state: AgentState) -> dict:
    print("\n[Agent 2: ML/DL Architect] Designing candidate architectures...", flush=True)
    llm = get_llm(temperature=0.2)
    structured_llm = llm.with_structured_output(ArchitectDecision)

    task_type = state.get("task_type", "classification")
    profile = {key: value for key, value in state.get("dataset_profile", {}).items() if key != "sample_rows"}
    modality = profile.get("modality", "tabular")
    tier_guidelines = _get_tier_guidelines(task_type, modality)

    prompt = f"""
    You are a Principal ML & Deep Learning Architect.
    Based on the dataset profile and task below, propose exactly 3 candidate model architectures (`Option_A`, `Option_B`, `Option_C`) to train on Google Colab, AND select the single best `recommended_option_id` for this specific case.

    ARCHITECTURE TIERS FOR THIS TASK:
    {tier_guidelines}

    SELECTION RULES FOR `recommended_option_id`:
    - Evaluate dataset size, feature types, class count, mask type, and Google Colab T4 GPU / CPU efficiency.
    - For small-to-medium tabular datasets (under ~50,000 rows), gradient boosted trees (`Option_A`) are typically the strongest and fastest choice unless high-cardinality sparse IDs favor neural embeddings.
    - For medical or binary image segmentation (e.g., MRI masks), `Unet` / `UnetPlusPlus` (`Option_A` or `Option_B`) often give sharper boundaries and more stable convergence than heavy transformers on modest dataset sizes, while `Segformer` (`Option_C`) excels on larger or multi-scale complex scenes.
    - For image classification, balance overfitting risk on dataset size vs. representational power (e.g., ConvNeXt/ResNet50 vs. Swin Transformer).
    - Pick the option that genuinely achieves the best accuracy-to-training-reliability tradeoff for THIS exact dataset — do not blindly default to Option_C.

    Task Type: {task_type}
    Target Column: {state.get('target_column', 'unknown')}
    Dataset Profile:
    {json.dumps(profile, indent=2)}
    """

    result: ArchitectDecision = structured_llm.invoke(prompt)

    proposals_list = []
    for p in result.proposals:
        item = p.model_dump()
        is_best = item["option_id"] == result.recommended_option_id
        item["is_recommended"] = is_best
        if is_best:
            item["recommendation_reason"] = result.recommendation_reason
        proposals_list.append(item)

    print(
        f"[Agent 2: ML/DL Architect] Generated {len(proposals_list)} proposals. "
        f"Recommended: {result.recommended_option_id}",
        flush=True,
    )
    print(f"[Agent 2: ML/DL Architect] Reason     : {result.recommendation_reason}", flush=True)

    return {
        "proposals": proposals_list,
        "user_choice": result.recommended_option_id,
    }