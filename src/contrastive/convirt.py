import os
from typing import Optional

from huggingface_hub import snapshot_download
from dlilp import VLMModel


CONVIRT_REPO_ID = "jusiro2/CONVIRT"
BASE_SAVE_DIR = '/project/hnguyen2/trungtq/.cache/trained_weight'

def save_convirt(model: VLMModel, save_dir: str) -> None:
    """Save a fine-tuned ConVIRT checkpoint."""
    save_dir = os.path.join(BASE_SAVE_DIR, save_dir)
    os.makedirs(save_dir, exist_ok=True)
    
    model.save_pretrained(save_dir)
    print(f"ConVIRT model saved to {save_dir}")


def load_convirt(
    cache_dir: Optional[str] = None,
    model_path: Optional[str] = None,
) -> VLMModel:
    """Load ConVIRT from a fine-tuned checkpoint or the pretrained model."""
    if model_path is not None:
        return VLMModel.from_pretrained(model_path)

    # Download and cache the ClinicalBERT model first
    snapshot_download(
        repo_id="emilyalsentzer/Bio_ClinicalBERT",
        cache_dir=cache_dir
    )   

    convirt_path = snapshot_download(
        repo_id=CONVIRT_REPO_ID, cache_dir=cache_dir
    )

    model = VLMModel.from_pretrained(convirt_path, cache_dir=convirt_path)

    print("ConVIRT loaded successfully!")
    return model