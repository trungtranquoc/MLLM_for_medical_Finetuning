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

from src.contrastive.medclip import load_medclip, save_medclip
from src.data_loader.data_loader import VQADataLoader
from src.loader import load_datasets
from src.peft.lora import apply_lora


def _move_to_device(inputs: Any, device: torch.device) -> Any:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }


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


def _prepare_images(images: list[Any], device: torch.device) -> torch.Tensor:
    processed = []
    for image in images:
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))
        image = image.convert("L")
        width, height = image.size
        canvas_size = max(224, width, height)
        canvas = Image.new("L", (canvas_size, canvas_size), 0)
        canvas.paste(image, ((canvas_size - width) // 2, (canvas_size - height) // 2))
        image = canvas.resize((224, 224), Image.Resampling.BICUBIC)
        image_tensor = torch.from_numpy(np.asarray(image, dtype=np.float32)).unsqueeze(0) / 255
        image_tensor = (image_tensor - 0.5862785803043838) / 0.27950088968644304
        processed.append(image_tensor)
    return torch.stack(processed).to(device)


def _candidate_logits(
    model: Any,
    processor: Any,
    images: list[Any],
    questions: list[str],
    candidates: list[list[str]],
    device: torch.device,
) -> torch.Tensor:
    texts = [
        f"{question} Answer: {candidate}"
        for question, question_candidates in zip(questions, candidates)
        for candidate in question_candidates
    ]
    image_inputs = {"pixel_values": _prepare_images(images, device)}
    text_inputs = _move_to_device(
        processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ),
        device,
    )

    image_embeddings = F.normalize(
        model.vision_model(**image_inputs),
        dim=-1,
    )
    text_embeddings = F.normalize(
        model.text_model(
            text_inputs["input_ids"],
            text_inputs["attention_mask"],
        ),
        dim=-1,
    )
    similarities = model.compute_logits(image_embeddings, text_embeddings)

    logits = []
    text_offset = 0
    for image_index, question_candidates in enumerate(candidates):
        candidate_count = len(question_candidates)
        logits.append(
            similarities[image_index, text_offset : text_offset + candidate_count]
        )
        text_offset += candidate_count
    return torch.nn.utils.rnn.pad_sequence(
        logits,
        batch_first=True,
        padding_value=-torch.inf,
    )


def train_medclip(
    model: Any,
    processor: Any,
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
    
    print(f"Number of trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    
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
            logits = _candidate_logits(
                model, processor, images, questions, candidates, resolved_device
            )
            targets = torch.tensor(target_indices, dtype=torch.long, device=resolved_device)
            loss = F.cross_entropy(logits, targets)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            epoch_loss += loss.item() * len(images)

        average_loss = epoch_loss / len(dataset)
        progress.set_postfix(loss=f"{average_loss:.4f}")
        history.append({"epoch": float(epoch + 1), "loss": average_loss})
        print(f"Epoch {epoch + 1}/{epochs} - loss: {average_loss:.4f}")
    return history


def infer_medclip(
    model: Any,
    processor: Any,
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
            logits = _candidate_logits(
                model, processor, images, questions, candidates, resolved_device
            )
            targets = torch.tensor(target_indices, dtype=torch.long, device=resolved_device)
            total_loss += F.cross_entropy(logits, targets, reduction="sum").item()
            predicted_indices = logits.argmax(dim=1).tolist()

            for question, question_candidates, target_index, predicted_index, question_logits in zip(
                questions, candidates, target_indices, predicted_indices, logits
            ):
                is_correct = predicted_index == target_index
                predictions.append(
                    {
                        "question": question,
                        "candidates": question_candidates,
                        "predicted_answer": question_candidates[predicted_index],
                        "correct_answer": question_candidates[target_index],
                        "predicted_index": predicted_index,
                        "correct_index": target_index,
                        "probabilities": question_logits.softmax(dim=0).cpu().tolist(),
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
    model, processor = load_medclip(
        cache_dir=args.cache_dir,
        vision_architecture=args.vision_architecture,
    )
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

    _, metrics = infer_medclip(model, processor, test_dataset, batch_size=args.batch_size, device=args.device)
    print(f"Test metrics before training: {metrics}")
    train_medclip(
        model, processor, dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        device=args.device,
        max_grad_norm=args.max_grad_norm,
        lora_r=args.lora_r,
        lora_encoder=args.lora_encoder,
    )
    _, metrics = infer_medclip(model, processor, test_dataset, batch_size=args.batch_size, device=args.device)
    print(f"Test metrics after training: {metrics}")
    mode = f"lora_{args.lora_r}_{args.lora_encoder}" if args.lora_r is not None else "full"
    save_medclip(model, processor, f"medclip/{args.dataset}_{mode}_finetuned", args.vision_architecture)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--vision_architecture", choices=["resnet-50", "vit"], default="resnet-50")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lora_r", type=int, default=None)
    parser.add_argument("--lora_encoder", choices=["vision", "text", "both"], default="text")
    main(parser.parse_args())
