from torch.utils.data import Dataset
from datasets import load_dataset
import numpy as np
import torch
from PIL import Image

from typing import Optional, Tuple

def load_vqa_rad_dataset(cache_dir: Optional[str] = None, mode: str = "train", 
                         return_raw_image: bool = False, answer_type: str = "full") -> Tuple[list[torch.Tensor], list[str], list[str]]:
    """
    Load the VQA-RAD dataset and return the images, questions, and answers.
    
    Returns:
        images (list of torch.Tensor): List of image tensors.
        questions (list of str): List of questions.
        answers (list of str): List of answers.
    """
    ds = load_dataset("flaviagiammarino/vqa-rad", cache_dir=cache_dir)
    if mode not in ["train", "test", "full"]:
        raise ValueError(f"Invalid mode: {mode}. Choose 'train' or 'test' or 'full'.")
    
    if mode == "full":
        train_images, train_questions, train_answers = load_vqa_rad_dataset(cache_dir=cache_dir, mode="train", return_raw_image=return_raw_image, answer_type=answer_type)
        test_images, test_questions, test_answers = load_vqa_rad_dataset(cache_dir=cache_dir, mode="test", return_raw_image=return_raw_image, answer_type=answer_type)
        images = train_images + test_images
        questions = train_questions + test_questions
        answers = train_answers + test_answers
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
                torch.from_numpy(np.asarray(image)).permute(2, 0, 1)
                if np.asarray(image).ndim == 3
                else torch.from_numpy(np.asarray(image)).unsqueeze(0)
                for image in dataset_split["image"]
            ]

    return images, questions, answers