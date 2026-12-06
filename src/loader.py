import torch
import os
from typing import Optional, Any, cast

from data_loader.slake import load_slake_dataset
from data_loader.vqa_rad import load_vqa_rad_dataset
from data_loader.path_vqa import load_path_vqa_dataset

LLAMA_PATH = os.environ.get("LLAMA_PATH", "models/llama-7b-hf")
CACHE_DIR = os.environ.get("CACHE_DIR", None)           # In local computer, the dataset auto save into ~/.cache/huggingface/datasets, you can set CACHE_DIR to change the path.

def load_datasets(dataset_name: str, cache_dir: Optional[str] = CACHE_DIR, mode: str="full", 
                  return_raw_image: bool=True, answer_type: str = "full") -> tuple[list[torch.Tensor], list[str], list[str]]:
    if answer_type not in ["open", "closed", "full"]:
        raise ValueError(f"Invalid answer_type: {answer_type}. Choose 'open', 'closed', or 'full'.")
    
    if dataset_name == "vqa_rad":
        return load_vqa_rad_dataset(cache_dir=cache_dir, mode=mode, return_raw_image=return_raw_image, answer_type=answer_type)
    elif dataset_name == "slake":
        return load_slake_dataset(cache_dir=cache_dir, mode=mode, return_raw_image=return_raw_image, answer_type=answer_type)
    elif dataset_name == "path_vqa":
        return load_path_vqa_dataset(cache_dir=cache_dir, mode=mode, return_raw_image=return_raw_image, answer_type=answer_type)
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")