import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from PIL import Image

@dataclass
class CandidatesAnswerObject:
    question: str
    candidates: list[str]
    
DEFAULT_OPEN_OUTPUT_FILE = Path("data/open_ended_candidates.json")
DEFAULT_CLOSED_OUTPUT_FILE = Path("data/closed_ended_candidates.json")

    
def question_hash_key(question: str) -> str:
    normalized_question = question.lower().strip()
    return hashlib.sha256(normalized_question.encode("utf-8")).hexdigest()


def scoring_closed_ended_answer(predicted: list, ground_truth: list):
    accepted_answers = ['yes', 'no']
    predicted = [pred.lower() for pred in predicted]
    ground_truth = [gt.lower() for gt in ground_truth]

    for idx, (pred, gt) in enumerate(zip(predicted, ground_truth)):
        if pred not in accepted_answers:
            print(f"[Warning] Invalid predicted answer at index {idx}: {pred}")
        if gt not in accepted_answers:
            print(f"[Warning] Invalid ground truth answer at index {idx}: {gt}")
    
    yes_correct = sum(pred == 'yes' and gt == 'yes' for pred, gt in zip(predicted, ground_truth))
    no_correct = sum(pred == 'no' and gt == 'no' for pred, gt in zip(predicted, ground_truth))
    total_correct = sum(pred == gt for pred, gt in zip(predicted, ground_truth))
    
    return yes_correct, no_correct, total_correct

def closed_ended_answer_normalize(answer: str) -> str:
    """
        Normalize the given closed-ended answer string to only 'yes' or 'no'.
    """
    answer = answer.strip().lower()
    if answer.startswith("yes"):
        return "yes"
    elif answer.startswith("no"):
        return "no"
    else:
        return answer
    
def load_candidates_dict(
    mode: str,
    output_path: Path = DEFAULT_OPEN_OUTPUT_FILE,
) -> dict[str, CandidatesAnswerObject]:
    if mode == "closed":
        output_path = DEFAULT_CLOSED_OUTPUT_FILE
    elif mode == "open":
        output_path = DEFAULT_OPEN_OUTPUT_FILE
        
    if not output_path.exists():
        return {}

    records = json.loads(output_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(
            f"Expected {output_path} to contain a JSON list of question/candidate records."
        )

    answers_by_hash: dict[str, CandidatesAnswerObject] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"Invalid record in {output_path}: expected a JSON object.")

        question = record.get("question")
        candidates = record.get("candidates")
        if not isinstance(question, str) or not isinstance(candidates, list):
            raise ValueError(
                f"Invalid record in {output_path}: expected string question and list candidates."
            )
        if not all(isinstance(candidate, str) for candidate in candidates):
            raise ValueError(
                f"Invalid record in {output_path}: candidates must contain only strings."
            )

        answer_object = CandidatesAnswerObject(
            question=question,
            candidates=candidates,
        )
        answers_by_hash[question_hash_key(question)] = answer_object

    return answers_by_hash


def save_candidates_dict(
    answers_by_hash: dict[str, CandidatesAnswerObject],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "question": answer_object.question,
            "candidates": answer_object.candidates,
        }
        for answer_object in answers_by_hash.values()
    ]
    temporary_path = output_path.with_suffix(f"{output_path.suffix}.tmp")
    print(f"Saving {len(records)} records to {output_path} (temporary file: {temporary_path})")
    
    temporary_path.write_text(
        json.dumps(records, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(output_path)