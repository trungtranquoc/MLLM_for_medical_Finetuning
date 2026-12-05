import re
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from PIL import Image
import sys
import dotenv
import argparse

from tqdm import tqdm

sys.path.append("src")
dotenv.load_dotenv()

from src.preprocess import extract_closed_candidates_by_gpt, extract_open_candidates_by_gpt
from src.loader import load_datasets
from src.utils import question_hash_key, load_candidates_dict, CandidatesAnswerObject, save_candidates_dict, DEFAULT_CLOSED_OUTPUT_FILE

def main(args):
    test_images, test_question, test_answer = load_datasets(args.dataset, mode=args.mode, answer_type='closed', return_raw_image=True)
    if args.num_questions is not None:
        test_images = test_images[:args.num_questions]
        test_question = test_question[:args.num_questions]
        test_answer = test_answer[:args.num_questions]
        
    print(f"Loaded {len(test_images)} test images, {len(test_question)} questions, and {len(test_answer)} answers.")
    
    output_path = Path(args.output_file)
    candidates_dict = load_candidates_dict(mode='closed', output_path=output_path)
    unique_answers = set()
    
    for idx, (img, question, answer) in tqdm(enumerate(zip(test_images, test_question, test_answer)), total=len(test_images), desc="Processing questions"):
        hash_key = question_hash_key(question)                          # Hash key does not need to append answer for closed-ended questions since the candidates are the same for the same question regardless of the answer.
        if args.refresh_existing or hash_key not in candidates_dict:
            # Extract the candidate answers using the GPT models.
            candidates = extract_closed_candidates_by_gpt(question, answer)
            answer_object = CandidatesAnswerObject(question=question, candidates=candidates)
            candidates_dict[hash_key] = answer_object
            
        if idx+1 % 10 == 0:  # Save every 10 questions processed
            save_candidates_dict(candidates_dict, output_path)
            print(f"Saved candidates for {idx+1} questions to {output_path}.")
        
        unique_answers.add(answer.lower())

    save_candidates_dict(candidates_dict, output_path)
    candidates_set = {
        candidate.lower()
        for answer_object in candidates_dict.values()
        for candidate in answer_object.candidates
    }
    print(f"Total objects created: {len(candidates_dict)}")
    print(f"Total unique candidates: {len(candidates_set)}")
    print(f"Unique answers: {len(unique_answers)}")
    print("="*40)
    print(f"Detect answer that do not appear in candidates: {len(unique_answers - candidates_set)} - {sorted(unique_answers - candidates_set)}")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="vqa_rad", help="Name of the dataset to process (e.g., 'vqa_rad', 'slake', 'path_vqa')")
    parser.add_argument("--mode", type=str, default="test", help="Mode of the dataset to process (e.g., 'test', 'train', 'val', 'full')")
    parser.add_argument("--num-questions", type=int, default=None, help="Number of questions to process.")
    parser.add_argument(
        "--refresh-existing",
        action="store_true",
        help="Regenerate candidates for questions already present in the output file.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=DEFAULT_CLOSED_OUTPUT_FILE,
        help="JSON file where all unique questions and candidate answers are saved.",
    )
    args = parser.parse_args()
    
    main(args)