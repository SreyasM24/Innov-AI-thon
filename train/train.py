"""LoRA fine-tuning. Run from the repo root on one GPU:

CUDA_VISIBLE_DEVICES=0 python -m train.train --data data/train_r1.jsonl --out weights/r1

Saves the merged model in --out and the logs the rules ask for in logs/<name of --out>/.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)

from eval.score import read_jsonl
from solve import messages, weights_info

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--max-steps", type=int, default=-1, help="for quick test runs")
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--accumulate", type=int, default=4)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--max-length", type=int, default=2048)
ap.add_argument("--seed", type=int, default=2027)
args = ap.parse_args()
set_seed(args.seed)

tok = AutoTokenizer.from_pretrained(args.model)


def encode(p):
    # Same prompt as solve.py; only the solution counts towards the loss.
    prompt = tok.apply_chat_template(messages(p["question"]), tokenize=False, add_generation_prompt=True, enable_thinking=False)
    a = tok(prompt, add_special_tokens=False)["input_ids"]
    b = tok(p["solution"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    return {"input_ids": a + b, "attention_mask": [1] * len(a + b), "labels": [-100] * len(a) + b}


rows = [encode(p) for p in read_jsonl(args.data)]
kept = [r for r in rows if len(r["input_ids"]) <= args.max_length]
print(f"{len(kept)} examples, {len(rows) - len(kept)} dropped as too long")

cuda = torch.cuda.is_available()
bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
half = torch.bfloat16 if bf16 else torch.float16
base = AutoModelForCausalLM.from_pretrained(args.model, dtype=half if cuda else torch.float32)
base.config.use_cache = False
base.enable_input_require_grads()
model = get_peft_model(base, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()

logs = Path("logs") / Path(args.out).name
trainer = Trainer(
    model=model, train_dataset=kept, data_collator=DataCollatorForSeq2Seq(tok, label_pad_token_id=-100),
    args=TrainingArguments(output_dir=f"checkpoints/{Path(args.out).name}", num_train_epochs=args.epochs, max_steps=args.max_steps,
                           per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accumulate, learning_rate=args.lr,
                           lr_scheduler_type="cosine", warmup_steps=20, logging_steps=10, save_steps=200, save_total_limit=1,
                           gradient_checkpointing=True, bf16=bf16, fp16=cuda and not bf16, seed=args.seed, report_to="none"))
started = time.time()
trainer.train()
hours = (time.time() - started) / 3600
history = trainer.state.log_history

adapter = f"checkpoints/{Path(args.out).name}/adapter"
model.save_pretrained(adapter)
del model, trainer, base
# Merge into a fresh bf16 copy so the saved weights match the base model's precision.
merged = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16), adapter).merge_and_unload()
merged.save_pretrained(args.out)
tok.save_pretrained(args.out)

logs.mkdir(parents=True, exist_ok=True)
(logs / "config.json").write_text(json.dumps(vars(args), indent=2))
(logs / "history.json").write_text(json.dumps(history, indent=2))
(logs / "run.json").write_text(json.dumps({"hardware": torch.cuda.get_device_name(0) if cuda else "CPU", "gpu_hours": round(hours, 3) if cuda else 0,
                                           "train_hours": round(hours, 3), "examples": len(kept), "torch": torch.__version__, **weights_info(args.out)}, indent=2))
print("saved", args.out, "and", logs)
