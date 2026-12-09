import argparse
from finetune_biovil_t import main as finetune_biovil_t_main
from finetune_convirt import main as finetune_convirt_main
from finetune_medclip import main as finetune_medclip_main
from finetune_pubmedclip import main as finetune_pubmedclip_main

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=["biovil_t", "convirt", "medclip", "pubmedclip"])
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lora_r", type=int, default=None)
    parser.add_argument("--lora_encoder", choices=["text"], default="text")
    args = parser.parse_args()
    
    if args.model == "biovil_t":
        finetune_biovil_t_main(args)
    elif args.model == "convirt":
        finetune_convirt_main(args)
    elif args.model == "medclip":
        finetune_medclip_main(args)
    elif args.model == "pubmedclip":
        finetune_pubmedclip_main(args)