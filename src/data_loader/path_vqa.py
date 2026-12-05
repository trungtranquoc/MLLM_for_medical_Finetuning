from torch.utils.data import Dataset
from datasets import load_dataset
import numpy as np
import torch

from typing import Optional, Tuple

def _convert_CYMK_to_RGB(image: torch.Tensor) -> torch.Tensor:
    """
    Convert a CYMK image tensor to RGB format.
    
    Args:
        image (torch.Tensor): A 4-channel CYMK image tensor of shape (4, H, W).
        
    Returns:
        torch.Tensor: A 3-channel RGB image tensor of shape (3, H, W).
    """
    if image.shape[0] != 4:
        raise ValueError("Input image must have 4 channels (CYMK).")
    
    # Convert CYMK to RGB using the formula
    C, Y, M, K = image[0], image[1], image[2], image[3]
    R = (1 - C) * (1 - K)
    G = (1 - M) * (1 - K)
    B = (1 - Y) * (1 - K)
    
    rgb_image = torch.stack([R, G, B], dim=0)
    return rgb_image

def load_path_vqa_dataset(cache_dir: Optional[str] = None, mode: str = "train", 
                          return_raw_image: bool = False, answer_type: str = "full") -> Tuple[list[torch.Tensor], list[str], list[str]]:
    """
    Load the PATH-VQA dataset and return the images, questions, and answers.
    
    Returns:
        images (list of torch.Tensor): List of image tensors.
        questions (list of str): List of questions.
        answers (list of str): List of answers.
    """
    ds = load_dataset("flaviagiammarino/path-vqa", cache_dir=cache_dir)
    if mode not in ["train", "test", "validation", "full"]:
        raise ValueError(f"Invalid mode: {mode}. Choose 'train' or 'test' or 'validation' or 'full'.")
    
    if mode == "full":
        train_images, train_questions, train_answers = load_path_vqa_dataset(cache_dir=cache_dir, mode="train", return_raw_image=return_raw_image, answer_type=answer_type)
        test_images, test_questions, test_answers = load_path_vqa_dataset(cache_dir=cache_dir, mode="test", return_raw_image=return_raw_image, answer_type=answer_type)
        validation_images, validation_questions, validation_answers = load_path_vqa_dataset(cache_dir=cache_dir, mode="validation", return_raw_image=return_raw_image, answer_type=answer_type)
        images = train_images + test_images + validation_images
        questions = train_questions + test_questions + validation_questions
        answers = train_answers + test_answers + validation_answers
    else:
        dataset_split = ds[mode]
        if answer_type == "open":
            dataset_split = dataset_split.filter(lambda x: x["answer"] != "yes" and x["answer"] != "no")
        elif answer_type == "closed":
            dataset_split = dataset_split.filter(lambda x: x["answer"] == "yes" or x["answer"] == "no")
        elif answer_type == "full":
            pass  # No filtering needed
        else:
            raise ValueError(f"Invalid answer_type: {answer_type}. Choose 'open', 'closed', or 'full'.")

        questions = list(dataset_split["question"])
        answers = list(dataset_split["answer"])

        if return_raw_image:
            images = list(dataset_split["image"])
        else:
            images = [
                _convert_CYMK_to_RGB(torch.from_numpy(np.asarray(image)).permute(2, 0, 1))
                if np.asarray(image).ndim == 3 and np.asarray(image).shape[2] == 4
                else torch.from_numpy(np.asarray(image)).permute(2, 0, 1)
                if np.asarray(image).ndim == 3
                else torch.from_numpy(np.asarray(image)).unsqueeze(0)
                for image in dataset_split["image"]
        ]

    return images, questions, answers