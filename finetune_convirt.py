import argparse
import sys
from typing import Any

import dotenv
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image

dotenv.load_dotenv(".env")
sys.path.append("src")

from src.contrastive.convirt import load_convirt, save_convirt
from src.data_loader.data_loader import VQADataLoader
from src.loader import load_datasets
from src.peft.lora import apply_lora, lora


def _collate_batch(
    batch: list[tuple[Any, str, list[str], list[int]]],
) -> tuple[list[Any], list[str], list[list[str]], list[int]]:
    images, questions, candidates, labels = zip(*batch)
    target_indices = []
    for question, question_labels in zip(questions, labels):
        if 1 not in question_labels:
            raise ValueError(f"No correct candidate found for question: {question}")
        target_indices.append(question_labels.index(1))
    return list(images), list(questions), list(candidates), target_indices


def _preprocess_images(
    model: Any,
    images: list[Any],
    device: torch.device,
) -> torch.Tensor:
    processed = []
    for image in images:
        if isinstance(image, Image.Image):
            image_array = np.asarray(image.convert("RGB"))
        else:
            image_array = np.asarray(image)
            if image_array.ndim == 3 and image_array.shape[0] in (1, 3, 4):
                image_array = np.transpose(image_array, (1, 2, 0))
            if image_array.ndim == 2:
                image_array = np.repeat(image_array[..., None], 3, axis=2)
            elif image_array.shape[2] == 1:
                image_array = np.repeat(image_array, 3, axis=2)
            elif image_array.shape[2] == 4:
                image_array = np.asarray(
                    Image.fromarray(image_array).convert("RGB")
                )
            elif image_array.shape[2] != 3:
                raise ValueError(
                    f"Expected a grayscale, RGB, or CMYK image; got shape {image_array.shape}."
                )

        if image_array.dtype != np.float32:
            image_array = image_array.astype(np.float32)
        if image_array.max() > 0:
            image_array /= 255
        image_array = np.transpose(image_array, (2, 0, 1))

        image_tensor = torch.from_numpy(image_array).unsqueeze(0)
        height, width = image_tensor.shape[-2:]
        scale = max(height, width) / model.image_size
        resized_height = int(height / scale)
        resized_width = int(width / scale)
        image_tensor = torch.nn.functional.interpolate(
            image_tensor,
            size=(resized_height, resized_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        image_tensor = F.pad(
            image_tensor,
            (0, model.image_size - resized_width, 0, model.image_size - resized_height),
        )
        processed.append(image_tensor.squeeze(0))
    return torch.stack(processed).to(device=device, dtype=torch.float32)


def _tokenize_text(
    model: Any,
    questions: list[str],
    candidates: list[list[str]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    texts = [
        f"{question} Answer: {candidate}"
        for question, question_candidates in zip(questions, candidates)
        for candidate in question_candidates
    ]
    tokens = model.text_model.tokenize(texts)
    return (
        tokens["input_ids"].to(device=device, dtype=torch.long),
        tokens["attention_mask"].to(device=device, dtype=torch.long),
    )


def _candidate_logits(
    model: Any,
    images: list[Any],
    questions: list[str],
    candidates: list[list[str]],
    device: torch.device,
) -> torch.Tensor:
    image_embeddings = model.vision_model(_preprocess_images(model, images, device))
    input_ids, attention_mask = _tokenize_text(model, questions, candidates, device)
    text_embeddings = model.text_model(input_ids, attention_mask)
    similarities = model.compute_logits(image_embeddings, text_embeddings)

    logits = []
    text_offset = 0
    for image_index, question_candidates in enumerate(candidates):
        candidate_count = len(question_candidates)
        logits.append(
            similarities[image_index, text_offset : text_offset + candidate_count]
        )
        text_offset += candidate_count
    return torch.nn.utils.rnn.pad_sequence(logits, batch_first=True, padding_value=-torch.inf)


def train_convirt(
    model: Any,
    dataset: VQADataLoader,
    *,
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 5e-6,
    weight_decay: float = 0.01,
    device: str | torch.device | None = None,
    max_grad_norm: float | None = 1.0,
    lora_r: int | None = None,
    lora_encoder: str = "text",
) -> list[dict[str, float]]:
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if lora_r is not None:
        apply_lora(
            model,
            lora_r,
            vision=lora_encoder in ("vision", "both"),
            text=lora_encoder in ("text", "both"),
        )
    model.to(resolved_device)
    
    print(f"Number of trainable parameters - Rank {lora_r} - {lora_encoder} - {sum(p.numel() for p in model.parameters() if p.requires_grad)}:")
    
    optimizer = AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=_collate_batch)
    history = []
    
    progress = tqdm(range(epochs), desc="Training")

    for epoch in progress:
        model.train()
        epoch_loss = 0.0
        for images, questions, candidates, target_indices in dataloader:
            logits = _candidate_logits(model, images, questions, candidates, resolved_device)
            targets = torch.tensor(target_indices, dtype=torch.long, device=resolved_device)
            loss = F.cross_entropy(logits, targets)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            epoch_loss += loss.item() * len(images)

        average_loss = epoch_loss / len(dataset)
        history.append({"epoch": float(epoch + 1), "loss": average_loss})
        progress.set_postfix(loss=f"{average_loss:.4f}")
        print(f"Epoch {epoch + 1}/{epochs} - loss: {average_loss:.4f}")
    return history


def infer_convirt(
    model: Any,
    dataset: VQADataLoader,
    *,
    batch_size: int = 8,
    device: str | torch.device | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(resolved_device)
    model.eval()
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate_batch)
    predictions = []
    total_loss = 0.0
    total_correct = 0

    with torch.no_grad():
        for images, questions, candidates, target_indices in tqdm(dataloader, desc="Inference"):
            logits = _candidate_logits(model, images, questions, candidates, resolved_device)
            targets = torch.tensor(target_indices, dtype=torch.long, device=resolved_device)
            total_loss += F.cross_entropy(logits, targets, reduction="sum").item()
            predicted_indices = logits.argmax(dim=1).tolist()

            for question, question_candidates, target_index, predicted_index, question_logits in zip(
                questions, candidates, target_indices, predicted_indices, logits
            ):
                probabilities = question_logits.softmax(dim=0).cpu().tolist()
                is_correct = predicted_index == target_index
                predictions.append(
                    {
                        "question": question,
                        "candidates": question_candidates,
                        "predicted_answer": question_candidates[predicted_index],
                        "correct_answer": question_candidates[target_index],
                        "predicted_index": predicted_index,
                        "correct_index": target_index,
                        "probabilities": probabilities,
                        "correct": is_correct,
                    }
                )
                total_correct += int(is_correct)

    count = len(predictions)
    return predictions, {
        "loss": total_loss / count if count else 0.0,
        "accuracy": total_correct / count if count else 0.0,
    }


def main(args: argparse.Namespace) -> None:
    model = load_convirt(cache_dir=args.cache_dir)
    
    images, questions, answers = load_datasets(
        dataset_name=args.dataset,
        mode="train",
        answer_type="full",
        return_raw_image=True,
    )
    test_images, test_questions, test_answers = load_datasets(
        dataset_name=args.dataset,
        mode="test",
        answer_type="full",
        return_raw_image=True,
    )
    dataset = VQADataLoader((images, questions, answers))
    test_dataset = VQADataLoader((test_images, test_questions, test_answers))
    
    train_convirt(
        model,
        dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        device=args.device,
        max_grad_norm=args.max_grad_norm,
        lora_r=args.lora_r,
        lora_encoder=args.lora_encoder,
    )
    save_convirt(model, f"convirt/{args.dataset}_full_finetuned")

    _, metrics = infer_convirt(model, test_dataset, batch_size=args.batch_size, device=args.device)
    print(f"Test metrics after training: {metrics}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lora_r", type=int, default=None)
    parser.add_argument("--lora_encoder", choices=["vision", "text", "both"], default="text")
    main(parser.parse_args())
