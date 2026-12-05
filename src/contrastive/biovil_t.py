import os
from os import PathLike
from typing import Optional, Union
import torch
from torch import nn

from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer


BIOVILT_MODEL_ID = "microsoft/BiomedVLP-BioViL-T"
BASE_SAVE_DIR = "/project/hnguyen2/trungtq/.cache/trained_weight"
Path = Union[str, PathLike]


def download_biovilt(cache_dir: Optional[Path] = None) -> str:
    """Download and cache the BioViL-T model and tokenizer."""
    model_dir = snapshot_download(
        repo_id=BIOVILT_MODEL_ID,
        cache_dir=os.fspath(cache_dir) if cache_dir is not None else None,
    )
    print(f"BioViL-T downloaded successfully to {model_dir}")
    return model_dir


def load_biovilt(
    model_path: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
):
    """Load BioViL-T from a fine-tuned checkpoint or Hugging Face."""
    if model_path is not None:
        source = os.fspath(model_path)
    else:
        source = download_biovilt(cache_dir=cache_dir)

    tokenizer = AutoTokenizer.from_pretrained(
        source,
        trust_remote_code=True,
        local_files_only=True,
    )
    model = AutoModel.from_pretrained(
        source,
        trust_remote_code=True,
        local_files_only=True,
    )
    model.score_head = None
    score_head_path = os.path.join(source, "biovilt_score_head.pt")
    if os.path.isfile(score_head_path):
        score_head = nn.Linear(model.config.projection_size, 1)
        score_head.load_state_dict(
            torch.load(score_head_path, map_location="cpu")
        )
        model.score_head = score_head
    return model, tokenizer


def save_biovilt(model, tokenizer, save_dir: Path) -> None:
    """Save a fine-tuned BioViL-T model and tokenizer."""
    save_dir = os.path.join(BASE_SAVE_DIR, os.fspath(save_dir))
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    if getattr(model, "score_head", None) is not None:
        torch.save(
            model.score_head.state_dict(),
            os.path.join(save_dir, "biovilt_score_head.pt"),
        )
    print(f"BioViL-T model and tokenizer saved to {save_dir}")