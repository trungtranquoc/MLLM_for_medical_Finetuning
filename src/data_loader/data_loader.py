from torch.utils.data import Dataset

from src.utils import load_candidates_dict, question_hash_key

class VQADataLoader(Dataset):
    def __init__(self, data):
        self.images, self.questions, self.answers = data
        self.candidates = []
        self.labels_masks = []
        
        # Load candidates for both open-ended and closed-ended questions
        self.candidates_dict = load_candidates_dict(mode='open')
        self.candidates_dict.update(load_candidates_dict(mode='closed'))

        if not (len(self.images) == len(self.questions) == len(self.answers)):
            raise ValueError("Images, questions, and answers must have the same length.")
        
        for idx, (img, question, answer) in enumerate(zip(self.images, self.questions, self.answers)):
            candidates = self.get_candidates_for_question(question, answer)
            self.candidates.append(candidates)
            if answer not in candidates:
                candidates.append(answer)
            self.labels_masks.append([1 if candidate.lower() == answer.lower() else 0 for candidate in candidates])
            
    def get_candidates_for_question(self, question, answer):
        try:
            answer_candidates = self.candidates_dict[question_hash_key(question + answer)]  # Search for open ended candidates first
        except KeyError:
            answer_candidates = self.candidates_dict[question_hash_key(question)]  # If not found, search for closed ended candidates
        return answer_candidates.candidates

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx: int):
        return (
            self.images[idx],
            self.questions[idx],
            self.candidates[idx],
            self.labels_masks[idx]
        )
    
    def items(self):
        """
            Generator that yields (image, question, candidates, labels) for each item in the dataset.
            This is useful for iterating through the dataset in a more memory-efficient manner.
        """
        for idx in range(len(self.images)):
            yield (
                self.images[idx],
                self.questions[idx],
                self.candidates[idx],
                self.labels_masks[idx]
            )
        
    def get_training_obj(self):
        """
            Unrolls the dataset into a list of tuples for training, where each tuple contains (image, question, candidate answer, label).
            This is useful for training models that require individual (image, question, candidate answer) pairs with corresponding labels.
        """
        training_obj = []
        for idx in range(len(self.images)):
            for candidate, label in zip(self.candidates[idx], self.labels_masks[idx]):
                training_obj.append((self.images[idx], self.questions[idx], candidate, label))
        return training_obj