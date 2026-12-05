"""
    LLAVA_MED MODEL INSTRUCTIONS
"""

LLAVA_MED_OPEN_ENDED_INSTRUCTION = (
    "Answer with exactly one single phrase that best describes the answer."
    "Do not provide an explanation or additional information."
    "Try to complete the answer within the given length limit."
)

LLAVA_MED_CLOSED_ENDED_INSTRUCTION = (
    "Answer with exactly either yes or no that best describe the answer."
)


"""
    MED_FLAMINGO MODEL INSTRUCTIONS
"""
closed_ended_instruction = "Only answer yes or no that best describe the problem."
open_ended_instruction = "Answer with exactly one single phrase that best describes the answer."

MED_FLAMINGO_OPEN_ENDED_INSTRUCTION = (
    "You are a helpful medical assistant. Answer the question about the image "
    f"{open_ended_instruction}"
    "information. <image>Question: {question} Answer:"
)

MED_FLAMINGO_CLOSED_ENDED_INSTRUCTION = (
    "You are a helpful medical assistant. Answer the question about the image "
    f"{closed_ended_instruction}"
    "information. <image>Question: {question} Answer:"
)