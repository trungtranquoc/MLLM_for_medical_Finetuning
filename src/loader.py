import torch
import os
from typing import Optional, Any, cast

from data_loader.slake import load_slake_dataset
from data_loader.vqa_rad import load_vqa_rad_dataset
from data_loader.path_vqa import load_path_vqa_dataset

from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path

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

def load_llava_model(model_version: str = "pretrained"):
    model_path = "microsoft/llava-med-v1.5-mistral-7b"
    
    if model_version == 'pretrained':
        tokenizer, model, image_processor, context_len = load_pretrained_model(
            model_path=model_path,
            model_base="liuhaotian/llava-v1.5-7b",
            model_name=get_model_name_from_path(model_path)
        )
    else:
        raise ValueError(f"Unknown model version: {model_version} or not implemented yet.")
    model = cast(Any, model)    
    return tokenizer, model, image_processor, context_len

def load_med_flamingo_model(model_version: str = "pretrained"):
    from open_flamingo import create_model_and_transforms
    from huggingface_hub import hf_hub_download
    from src.med_flamingo.processor import FlamingoProcessor
    
    if model_version == 'pretrained':
        llama_path = LLAMA_PATH
        if not os.path.exists(llama_path):
            raise ValueError('Llama model not yet set up, please check README for instructions!')

        model, image_processor, tokenizer = create_model_and_transforms(
            clip_vision_encoder_path="ViT-L-14",
            clip_vision_encoder_pretrained="openai",
            lang_encoder_path=llama_path,
            tokenizer_path=llama_path,
            cross_attn_every_n_layers=4
        )
        # load med-flamingo checkpoint:
        checkpoint_path = hf_hub_download("med-flamingo/med-flamingo", "model.pt")
        print(f'Downloaded Med-Flamingo checkpoint to {checkpoint_path}')
        model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'), strict=False)
        processor = FlamingoProcessor(tokenizer, image_processor)
    else:
        raise ValueError(f"Unknown model version: {model_version} or not implemented yet.")
    
    return tokenizer, model, image_processor, processor
    