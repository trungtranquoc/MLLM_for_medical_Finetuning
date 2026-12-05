import json
import os
import inspect
from typing import Optional

import torch
from medclip import (
    MedCLIPModel,
    MedCLIPProcessor,
    MedCLIPVisionModel,
    MedCLIPVisionModelViT,
)


BASE_SAVE_DIR = '/project/hnguyen2/trungtq/.cache/trained_weight'
WEIGHTS_NAME = "pytorch_model.bin"
CONFIG_NAME = "config.json"


def _create_processor() -> MedCLIPProcessor:
    processor = MedCLIPProcessor()
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        image_processor = getattr(processor, "feature_extractor", None)
    if image_processor is not None:
        image_processor.do_convert_rgb = False
        image_processor.size = 224
        image_processor.crop_size = 224
        image_processor.do_normalize = True
        image_processor.image_mean = [0.5862785803043838]
        image_processor.image_std = [0.27950088968644304]
    return processor


def _vision_class(vision_architecture: str):
    if vision_architecture == "resnet-50":
        return MedCLIPVisionModel
    if vision_architecture == "vit":
        return MedCLIPVisionModelViT
    raise ValueError(f"Unsupported vision architecture: {vision_architecture}")


def save_medclip(
    model: MedCLIPModel,
    processor: MedCLIPProcessor,
    save_dir: str,
    vision_architecture: str,
) -> None:
    """Save a fine-tuned MedCLIP model and its architecture metadata."""
    save_dir = os.path.join(BASE_SAVE_DIR, save_dir)
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, WEIGHTS_NAME))
    with open(os.path.join(save_dir, CONFIG_NAME), "w", encoding="utf-8") as file:
        json.dump({"vision_architecture": vision_architecture}, file)
    processor.save_pretrained(save_dir)
    print(f"MedCLIP model and processor saved to {save_dir}")


def load_medclip(
    cache_dir: Optional[str] = None,
    vision_architecture: str = "resnet-50",
    model_path: Optional[str] = None,
) -> tuple[MedCLIPModel, MedCLIPProcessor]:
    """Load MedCLIP from a fine-tuned checkpoint or pretrained weights."""
    if model_path is not None:
        with open(os.path.join(model_path, CONFIG_NAME), encoding="utf-8") as file:
            vision_architecture = json.load(file)["vision_architecture"]
        model = MedCLIPModel(vision_cls=_vision_class(vision_architecture))
        state_dict = torch.load(
            os.path.join(model_path, WEIGHTS_NAME),
            map_location="cpu",
        )
        model.load_state_dict(state_dict)
        processor = _create_processor()
        return model, processor

    model = MedCLIPModel(vision_cls=_vision_class(vision_architecture))
    pretrained_signature = inspect.signature(model.from_pretrained)
    if "cache_dir" in pretrained_signature.parameters:
        model.from_pretrained(cache_dir=cache_dir or "")
    else:
        checkpoint_dir = os.path.join(
            cache_dir or ".",
            "pretrained",
            "medclip-vit" if vision_architecture == "vit" else "medclip-resnet",
        )
        try:
            model.from_pretrained(input_dir=checkpoint_dir)
        except RuntimeError as error:
            if "text_model.model.embeddings.position_ids" not in str(error):
                raise
            state_dict = torch.load(
                os.path.join(checkpoint_dir, WEIGHTS_NAME),
                map_location="cpu",
            )
            state_dict.pop("text_model.model.embeddings.position_ids", None)
            model.load_state_dict(state_dict)
            print(f"Loaded MedCLIP checkpoint with obsolete position_ids removed from {checkpoint_dir}")
    return model, _create_processor()
