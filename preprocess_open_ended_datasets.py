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
from src.utils import question_hash_key, load_candidates_dict, CandidatesAnswerObject, save_candidates_dict, DEFAULT_OPEN_OUTPUT_FILE


def main(args):
    images, questions, answers = load_datasets(args.dataset, mode=args.mode, answer_type='open', return_raw_image=True)
    print(f"Loaded {len(images)} test images, {len(questions)} questions, and {len(answers)} answers.")
    
    output_path = Path(args.output_file)
    candidates_dict = load_candidates_dict(mode='open', output_path=output_path)
    previous_candidates_dict = load_candidates_dict(mode='other', output_path=Path('data/open_ended_candidates_old.json'))
    print("Loaded existing candidates dictionary with {} entries.".format(len(previous_candidates_dict)))
    
    unique_answers = set()
    count = 0
    
    for img, question, answer in tqdm(zip(images, questions, answers), total=len(images), desc="Processing questions"):
        hash_key = question_hash_key(question + answer)                                         # Hash key need to append answer so that we can generate different candidates for the same question with different answers.
        
        if args.refresh_existing or hash_key not in candidates_dict:
            if question_hash_key(question) in previous_candidates_dict.keys() and answer in previous_candidates_dict[question_hash_key(question)].candidates:
                # If the question exists with true answer in the previous candidates dictionary.
                candidates = previous_candidates_dict[question_hash_key(question)].candidates
            else:
                # If the question does not exist in the previous candidates dictionary, generate new candidates.
                candidates = extract_open_candidates_by_gpt(question, answer)
            answer_object = CandidatesAnswerObject(question=question + answer, candidates=candidates)
            candidates_dict[hash_key] = answer_object
            count += 1
            
            if count+1 % 25 == 0:  # Save every 25 questions processed
                save_candidates_dict(candidates_dict, output_path)
                print(f"Saved candidates for {count+1} questions to {output_path}.")
        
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
        default=DEFAULT_OPEN_OUTPUT_FILE,
        help="JSON file where all unique questions and candidate answers are saved.",
    )
    args = parser.parse_args()
    
    main(args)