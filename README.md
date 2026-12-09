# Adapting Contrastive Vision-Language Models for Medical Visual Question Answering via Low-Rank Adaptation

## 1. Project members

| Name | Student Id | Role |
| --- | --- | --- |
| Quoc Trung Tran | 2595303 | Paper Survey, Brainstorming, Data Collection, Setup Framework, Fine-tuning, Report Drafting |
| Quoc Hieu Tran | 2596999 | Paper Survey, Brainstorming, Model Setup, Report Drafting |

## 2. Project Description

In this project, we aim to adapt contrastive vision-language models for the task of medical visual question answering (VQA) using low-rank adaptation techniques. The goal is to enhance the performance of existing models in understanding and answering questions related to medical images, leveraging the strengths of contrastive learning and low-rank adaptation to improve model efficiency and accuracy. There are 4 models being used in this project, including ConVIRT, MedCLIP, BioVIL-T, and PubMedCLIP.

## 3. Run the project

To run the project, please follow the steps below:

1. Connect to your huggingface account, get the token and saved as `HF_TOKEN` in your environment variable.

2. Get your own OpenAI API key and saved as `API_KEY` in your environment variable (or other LLM API key with endpoint saved in `HTTP_URL`).

3. Preprocess the closed and open ended datasets:
```
python preprocess_open_ended_datasets.py --dataset=<dataset> --mode='full'
python preprocess_closed_ended_datasets.py --dataset=<dataset> --mode='full'
```
Where for `<dataset>`, you can choose from the following options: `vqa_rad`, `slake`, `path_vqa`. For open-ended setup, this will connect to your LLM API to generate answers for the questions in the dataset.

4. Start fine-tuning the model:
```
python main.py --model=<model> --dataset=<dataset> --lora_r=<lora_r>
```

Example usage for LoRA with `r=8`:
```
python main.py --model=biovil_t --dataset=vqa_rad --lora_r=8
```
Calling `main.py` without `--lora_r` will run the full fine-tuning.