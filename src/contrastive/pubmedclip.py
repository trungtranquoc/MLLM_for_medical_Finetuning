from os import PathLike
from typing import Optional, Union
import os

from transformers import CLIPModel, CLIPProcessor

BASE_SAVE_DIR = '/project/hnguyen2/trungtq/.cache/trained_weight'
PUBMEDCLIP_MODEL_ID = "flaviagiammarino/pubmed-clip-vit-base-patch32"
Path = Union[str, PathLike]


def save_pubmedclip(model, processor, save_dir: Path) -> None:
    """Save a fine-tuned PubMedCLIP model and its processor."""
    save_dir = os.path.join(BASE_SAVE_DIR, save_dir)
    model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)
    
    print(f"PubMedCLIP model and processor saved to {save_dir}")


def load_pubmedclip(
    model_path: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
):
    """Load PubMedCLIP from a fine-tuned checkpoint or the base model."""
    if model_path is not None:
        source = os.path.join(BASE_SAVE_DIR, model_path)
    else:
        source = PUBMEDCLIP_MODEL_ID
    model = CLIPModel.from_pretrained(source, cache_dir=cache_dir)
    processor = CLIPProcessor.from_pretrained(source, cache_dir=cache_dir)
    
    return model, processor