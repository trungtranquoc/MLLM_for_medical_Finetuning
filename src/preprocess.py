import json
import re
import random

from pydantic import BaseModel, Field, validator

from src.gpt_api import call_openrouter_api

GPT_MESSAGES_EXTRACT_CLOSED_CANDIDATES = [
    {
        "role": "system",
        "content": """You extract every valid answer candidate from a closed-ended medical VQA question.

Return only one valid JSON object with this exact shape:
{"candidates": ["candidate 1", "candidate 2"]}

Rules:
- Include every candidate explicitly listed in the question, preserving the question's meaning.
- If the question is binary and does not list choices, return ["yes", "no"].
- If the question lists three or more alternatives, include all of them.
- Do not include option labels such as "A)" or "B)".
- Do not include explanations, markdown, or any fields other than "candidates".

Examples:
Question: "Is the cardiac silhouette enlarged? (A) Yes (B) No (C) Cannot be determined"
Answer: {"candidates": ["Yes", "No", "Cannot be determined"]}

Question: "What is the lesion location: upper lobe, middle lobe, or lower lobe?"
Answer: {"candidates": ["upper lobe", "middle lobe", "lower lobe"]}

Question: "Does the image show a pleural effusion?"
Answer: {"candidates": ["yes", "no"]}""",
    },
]


GPT_MESSAGES_GENERATE_HARD_NEGATIVES = [
    {
        "role": "system",
        "content": """You are an expert in medical Visual Question Answering (VQA) and hard negative answer generation.

Your task is to generate exactly THREE plausible but incorrect candidate answers (hard negatives), given:
1. A medical VQA question.
2. Its ground-truth correct answer.

The generated answers will be used as challenging distractors in a multiple-choice medical VQA benchmark.

Return only one valid JSON object with this exact shape:
{"wrong_candidates": ["answer 1", "answer 2", "answer 3"]}

STRICT REQUIREMENTS:

1. SEMANTIC CONSISTENCY
- All generated candidates MUST belong to the same semantic category as the ground-truth answer.
- Identify what the question is asking (e.g., imaging modality, anatomical location, disease, abnormality, shape, size, color, count, tissue type, or spatial relationship).
- Generate alternatives that answer that exact question.
- Preserve the expected answer type, units, specificity, and level of granularity.
- Do NOT introduce answers from unrelated semantic categories.

2. HARD NEGATIVE GENERATION
- Generate plausible, challenging alternatives that could reasonably be confused with the correct answer.
- Prefer closely related medical concepts, anatomical structures, or visually similar findings.
- Avoid obviously irrelevant, absurd, or trivially distinguishable alternatives.
- All three candidates must be meaningfully distinct from one another.

3. INCORRECTNESS
- Never include the ground-truth answer or a synonym, abbreviation, or paraphrase of it.
- The candidates must represent alternative answers, not additional descriptions of the correct answer.
- Do not introduce negations that are actually equivalent to the ground truth.
- If the question contains predefined choices, prioritize incorrect choices from that list when appropriate, and generate additional plausible alternatives if needed.

4. QUESTION ALIGNMENT
- Match the precise attribute requested by the question.
- For questions about imaging modality, generate other imaging modalities.
- For questions about anatomical location, generate alternative anatomical locations at comparable specificity.
- For questions about laterality, preserve the left/right/bilateral/midline distinction when meaningful. Do not substitute superior/inferior directions for left/right distinctions.
- For questions about pathology, generate clinically plausible alternative findings or diagnoses.
- For numerical questions, generate plausible nearby numerical values using the same units.
- For questions about shape, texture, or appearance, generate alternative descriptions of that same visual property.

5. OUTPUT CONSTRAINTS
- Generate exactly THREE unique incorrect candidates.
- Keep each answer concise, ideally matching the format and length of the ground truth.
- Do not include the correct answer.
- Do not include explanations, markdown, option labels, or extra JSON fields.
- Do not invent image observations or clinical facts not provided in the input.

EXAMPLES:

Question: "What modality is used to take this image?"
Ground truth: "CT"
Output: {"wrong_candidates": ["MRI", "X-ray", "Ultrasound"]}

Question: "In which lung lobe is the lesion located?"
Ground truth: "left upper lobe"
Output: {"wrong_candidates": ["left lower lobe", "right upper lobe", "right lower lobe"]}

Question: "What abnormality is primarily shown in the image?"
Ground truth: "pneumothorax"
Output: {"wrong_candidates": ["pleural effusion", "atelectasis", "consolidation"]}

Question: "What imaging plane is shown?"
Ground truth: "axial"
Output: {"wrong_candidates": ["sagittal", "coronal", "oblique"]}

Question: "How many lesions are present?"
Ground truth: "3"
Output: {"wrong_candidates": ["2", "4", "5"]}

Remember: The goal is to produce challenging, context-consistent negative answers, not random unrelated choices."""
    }
]

class WrongCandidatesResponseObject(BaseModel):
    wrong_candidates: list[str] = Field(..., min_items=3, max_items=3)

    @validator("wrong_candidates")
    def validate_candidates(cls, candidates: list[str]) -> list[str]:
        cleaned_candidates = [candidate.strip() for candidate in candidates]

        if any(not candidate for candidate in cleaned_candidates):
            raise ValueError("Candidates must not be empty.")

        if len({candidate.casefold() for candidate in cleaned_candidates}) != 3:
            raise ValueError("Candidates must be unique.")

        return cleaned_candidates


class CandidatesResponseObject(BaseModel):
    candidates: list[str] = Field(..., min_items=2)

    @validator("candidates")
    def validate_candidates(cls, candidates: list[str]) -> list[str]:
        cleaned_candidates = [candidate.strip() for candidate in candidates]
        if any(not candidate for candidate in cleaned_candidates):
            raise ValueError("Candidates must not be empty.")
        if len({candidate.casefold() for candidate in cleaned_candidates}) != len(
            cleaned_candidates
        ):
            raise ValueError("Candidates must be unique.")
        return cleaned_candidates


def extract_closed_candidates_by_gpt(
    question: str, answer: str
) -> list[str]:
    if answer in ["yes", "no"]:
        return ["yes", "no"]
    
    messages = GPT_MESSAGES_EXTRACT_CLOSED_CANDIDATES + [
        {"role": "user", "content": f"**Question:** {question} \n**Answer:** {answer}"},
    ]
    response_text = call_openrouter_api(
        messages,
        reasoning_enabled=False,
    ).strip()

    if response_text.startswith("```") and response_text.endswith("```"):
        response_text = response_text.split("\n", 1)[1].rsplit("\n", 1)[0]

    try:
        response = CandidatesResponseObject.parse_raw(response_text)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not parse candidate list for question {question!r}. "
            f"Model response: {response_text!r}"
        ) from error

    return response.candidates


def extract_closed_candidates(question: str) -> list[str]:
    question_clean = question.lower().strip()

    if "choices:" in question_clean:
        choices_text = question_clean.split("choices:", 1)[1]
        options = re.findall(r"[a-d][\.\)]\s*([\w\s-]+)", choices_text)
        if options:
            return [opt.strip() for opt in options]

    or_match = re.search(r"\b([\w\s-]+)\s+or\s+([\w\s-]+)\??$", question_clean)
    if or_match:
        part1 = or_match.group(1)
        part2 = or_match.group(2)
        options = [opt.strip() for opt in part1.split(",")] + [part2.strip()]
        return [opt for opt in options if opt]

    return ["yes", "no"]

def extract_open_candidates_by_gpt(
    question: str,
    answer: str,
) -> list[str]:

    answer = answer.strip()

    # Truly binary questions cannot have 3 distinct
    # incorrect answers within the same answer space.
    if answer.casefold() in {"yes", "no"}:
        return ["yes", "no"]

    messages = GPT_MESSAGES_GENERATE_HARD_NEGATIVES + [
        {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                f"Ground truth: {answer}"
            ),
        }
    ]

    response_text = call_openrouter_api(
        messages,
        reasoning_enabled=False,
    ).strip()

    if response_text.startswith("```") and response_text.endswith("```"):
        response_text = response_text.split("\n", 1)[1].rsplit("\n", 1)[0]

    try:
        response = WrongCandidatesResponseObject.parse_raw(response_text)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Could not generate candidates for {question!r}. "
            f"Model response: {response_text!r}"
        ) from error

    negatives = response.wrong_candidates

    # Validate that no negative exactly matches the ground truth.
    if any(candidate.casefold() == answer.casefold()
           for candidate in negatives):
        raise ValueError(
            f"Generated negatives contain the ground truth: {answer!r}"
        )

    candidates = [answer] + negatives

    # Prevent always placing the correct answer first.
    random.shuffle(candidates)

    return candidates
