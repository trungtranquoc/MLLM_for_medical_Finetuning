from zipfile import ZipFile

from huggingface_hub import hf_hub_download
from torch.utils.data import Dataset
from datasets import load_dataset
import numpy as np
import torch
import os
from PIL import Image
from pathlib import Path

from tqdm import tqdm
from typing import Optional, Tuple

SLAKE_DOWNLOAD_PATH = Path(os.environ.get("SLAKE_DOWNLOAD_PATH", "data/slake_images"))

def _download_slake_images(redownload: bool = False) -> None:
    """
    Download the SLAKE images if they are not already present in the specified path.
    """
    if not SLAKE_DOWNLOAD_PATH.exists() or redownload:
        print("Not found image yet, hence start downloading SLAKE images...")
        os.makedirs(SLAKE_DOWNLOAD_PATH, exist_ok=True)
        image_zip = hf_hub_download(
            repo_id="BoKelvin/SLAKE",
            filename="imgs.zip",
            repo_type="dataset",
        )

        with ZipFile(image_zip) as archive:
            archive.extractall(SLAKE_DOWNLOAD_PATH)
    else:
        print("SLAKE images already downloaded. Skipping download.")

def _load_rgb_image(image_path):
    with Image.open(image_path) as image:
        rgb_image = image.convert("RGB")

    return torch.from_numpy(np.asarray(rgb_image)).permute(2, 0, 1)

def _find_image_path(image_name):
    direct_path = SLAKE_DOWNLOAD_PATH / image_name
    if direct_path.exists():
        return direct_path

    matches = list(SLAKE_DOWNLOAD_PATH.rglob(Path(image_name).name))
    if not matches:
        raise FileNotFoundError(f"Could not find image: {image_name}")
    return matches[0]

def load_images(image_names: list[str]):
    image_paths = [_find_image_path(image_name) for image_name in image_names]
    return [_load_rgb_image(path) for path in tqdm(image_paths, desc="Loading images")]

def load_raw_images(image_names: list[str]):
    image_paths = [_find_image_path(image_name) for image_name in image_names]
    return [Image.open(path).convert("RGB") for path in tqdm(image_paths, desc="Loading raw images")]

def load_slake_dataset(cache_dir: Optional[str] = None, mode: str = "train", 
                       return_raw_image: bool = False, answer_type: str = "full") -> Tuple[list, list[str], list[str]]:
    """
    Load the SLAKE dataset and return the images, questions, and answers.
    
    Returns:
        images (list of torch.Tensor): List of image tensors.
        questions (list of str): List of questions.
        answers (list of str): List of answers.
    """
    ds = load_dataset("BoKelvin/SLAKE", cache_dir=cache_dir)
    _download_slake_images()

    if mode not in ["train", "test", "validation", "full"]:
        raise ValueError(f"Invalid mode: {mode}. Choose 'train' or 'test' or 'validation' or 'full'.")
    
    if mode == "full":
        train_images, train_questions, train_answers = load_slake_dataset(cache_dir=cache_dir, mode="train", answer_type=answer_type, return_raw_image=return_raw_image)
        test_images, test_questions, test_answers = load_slake_dataset(cache_dir=cache_dir, mode="test", answer_type=answer_type, return_raw_image=return_raw_image)
        validation_images, validation_questions, validation_answers = load_slake_dataset(cache_dir=cache_dir, mode="validation", answer_type=answer_type, return_raw_image=return_raw_image)

        images = train_images + test_images + validation_images
        questions = train_questions + test_questions + validation_questions
        answers = train_answers + test_answers + validation_answers
    else:
        dataset_split = ds[mode]
        # In this assignment, we load only the english questions and answers
        dataset_split = dataset_split.filter(lambda x: x["q_lang"] == "en")

        if answer_type == "open":
            dataset_split = dataset_split.filter(lambda x: x["answer_type"] == "OPEN")
        elif answer_type == "closed":
            dataset_split = dataset_split.filter(lambda x: x["answer_type"] == "CLOSED")

        questions = list(dataset_split["question"])
        answers = list(dataset_split["answer"])

        if return_raw_image:
            images = load_raw_images(dataset_split["img_name"])
        else:
            images = load_images(dataset_split["img_name"])

    return images, questions, answers