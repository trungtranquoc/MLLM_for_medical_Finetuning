import sys
from typing import Any

import argparse
import dotenv
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

dotenv.load_dotenv(".env")
sys.path.append("src")

from src.contrastive.pubmedclip import load_pubmedclip, save_pubmedclip
from src.data_loader.data_loader import VQADataLoader
from src.loader import load_datasets
from src.peft.lora import apply_lora


def _move_to_device(inputs: Any, device: torch.device) -> Any:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }


def _collate_batch(batch: list[tuple[Any, str, list[str], list[int]]]) -> tuple[list[Any], list[str], list[list[str]], list[int]]:
    images, questions, candidates, labels = zip(*batch)
    target_indices = []

    for question_labels in labels:
        # if 1 not in question_labels:
        #     raise ValueError(f"Question {question_labels} - '{questions[labels.index(question_labels)]}' must have at least one correct candidate.")
        target_indices.append(question_labels.index(1))

    return list(images), list(questions), list(candidates), target_indices


def train_clip_model(
    model: Any, processor: Any, dataset: VQADataLoader, *,
    epochs: int = 3, batch_size: int = 8, learning_rate: float = 5e-6, weight_decay: float = 0.01,
    device: str | torch.device | None = None, max_grad_norm: float | None = 1.0,
    lora_r: int | None = None, lora_encoder: str = "text",
) -> list[dict[str, float]]:
    """Fine-tune PubMedCLIP to select the correct answer for each question."""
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

    progress = tqdm(range(epochs), desc=f"Training")
    
    for epoch in progress:
        model.train()
        epoch_loss = 0.0

        for images, questions, candidates, target_indices in dataloader:
            texts = [
                f"**Question:** {question}. **Answer:** {candidate}."
                for question_candidates, question in zip(candidates, questions)
                for candidate in question_candidates
            ]
            image_inputs = _move_to_device(processor(images=images, return_tensors="pt"), resolved_device)
            text_inputs = _move_to_device(
                processor(
                    text=texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ),
                resolved_device,
            )

            image_features = F.normalize(
                model.get_image_features(**image_inputs),
                dim=-1,
            )
            text_features = F.normalize(
                model.get_text_features(**text_inputs),
                dim=-1,
            )
            logit_scale = model.logit_scale.exp()

            similarities = (image_features @ text_features.T) * logit_scale
            losses = []
            text_offset = 0
            for image_index, question_candidates in enumerate(candidates):
                candidate_count = len(question_candidates)
                question_logits = similarities[image_index, text_offset : text_offset + candidate_count].unsqueeze(0)
                target = torch.tensor(
                    [target_indices[image_index]],
                    dtype=torch.long,
                    device=resolved_device,
                )
                losses.append(F.cross_entropy(question_logits, target))
                text_offset += candidate_count

            loss = torch.stack(losses).mean()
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


def infer_clip_model(
    model: Any,
    processor: Any,
    dataset: VQADataLoader,
    *,
    batch_size: int = 8,
    device: str | torch.device | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Run batched inference and return predictions and aggregate metrics."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(resolved_device)
    model.eval()
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_batch,
    )
    predictions = []
    total_loss = 0.0
    total_correct = 0

    with torch.no_grad():
        for images, questions, candidates, target_indices in tqdm(
            dataloader,
            desc="Inference",
        ):
            texts = [
                f"**Question:** {question}. **Answer:** {candidate}."
                for question_candidates, question in zip(candidates, questions)
                for candidate in question_candidates
            ]
            image_inputs = _move_to_device(
                processor(images=images, return_tensors="pt"),
                resolved_device,
            )
            text_inputs = _move_to_device(
                processor(
                    text=texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ),
                resolved_device,
            )

            image_features = F.normalize(
                model.get_image_features(**image_inputs),
                dim=-1,
            )
            text_features = F.normalize(
                model.get_text_features(**text_inputs),
                dim=-1,
            )
            similarities = (
                image_features @ text_features.T
            ) * model.logit_scale.exp()

            text_offset = 0
            for image_index, question_candidates in enumerate(candidates):
                candidate_count = len(question_candidates)
                question_logits = similarities[
                    image_index,
                    text_offset : text_offset + candidate_count,
                ]
                target_index = target_indices[image_index]
                predicted_index = int(question_logits.argmax().item())
                target = torch.tensor(
                    [target_index],
                    dtype=torch.long,
                    device=resolved_device,
                )
                loss = F.cross_entropy(question_logits.unsqueeze(0), target)
                probabilities = question_logits.softmax(dim=0).cpu().tolist()
                is_correct = predicted_index == target_index

                predictions.append(
                    {
                        "question": questions[image_index],
                        "candidates": question_candidates,
                        "predicted_answer": question_candidates[predicted_index],
                        "correct_answer": question_candidates[target_index],
                        "predicted_index": predicted_index,
                        "correct_index": target_index,
                        "probabilities": probabilities,
                        "correct": is_correct,
                    }
                )
                total_loss += loss.item()
                total_correct += int(is_correct)
                text_offset += candidate_count

    count = len(predictions)
    metrics = {
        "loss": total_loss / count if count else 0.0,
        "accuracy": total_correct / count if count else 0.0,
    }
    return predictions, metrics


def main(args) -> None:
    model, processor = load_pubmedclip(cache_dir="path_to_cache_dir")
    
    images, questions, answers = load_datasets(dataset_name=args.dataset, mode="train", answer_type="full", return_raw_image=True)
    test_images, test_questions, test_answers = load_datasets(dataset_name=args.dataset, mode="train", answer_type="full", return_raw_image=True)
    dataset = VQADataLoader((images, questions, answers))
    test_dataset = VQADataLoader((test_images, test_questions, test_answers))
    
    # predictions, metrics = infer_clip_model(model, processor, test_dataset)
    # print(f"Test metrics before training: {metrics}")
    
    train_clip_model(model, processor, dataset, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate, weight_decay=args.weight_decay, device=args.device, max_grad_norm=args.max_grad_norm, lora_r=args.lora_r, lora_encoder=args.lora_encoder)
        
    predictions, metrics = infer_clip_model(model, processor, test_dataset)
    print(f"Test metrics after training: {metrics}")
    
    # Save the model after training
    mode = f"lora_{args.lora_r}_{args.lora_encoder}" if args.lora_r is not None else "full"
    save_pubmedclip(model, processor, f"pubmedclip/{args.dataset}_{mode}_finetuned")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, help="Name of the dataset to use", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lora_r", type=int, default=None)
    parser.add_argument("--lora_encoder", choices=["vision", "text", "both"], default="text")
    args = parser.parse_args()
    main(args)
