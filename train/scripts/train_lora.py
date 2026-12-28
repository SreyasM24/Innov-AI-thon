"""Run 6 training: the official LoRA recipe (starter_kit/train_sft.py) with safe checkpoints.

    python scripts/train_lora.py --model weights/base --train e1_train.jsonl --out out/E1 --drive-dir DRIVE/E1

Training values, prompt, loss masking and Trainer settings are those of train_sft.py. What is different:
  * the data file is already chosen and ordered, so it is not shuffled here (the Trainer still shuffles as usual);
  * a checkpoint every 100 steps (the last 2 are kept), copied to --drive-dir under a temporary name and renamed
    when complete; a later run resumes from the newest complete one if the data and settings match;
  * it stops if the loss is NaN or infinite, and prints speed, time left and GPU memory.
--max-steps and --stop-after-steps are for testing only. --max-steps sets the schedule length; --stop-after-steps
saves a checkpoint and exits early without changing the schedule.

torch, transformers and peft are imported inside main(), so the checkpoint logic can be tested without them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "starter_kit"))
from prompt import build_prompt  # noqa: E402  (identical to train_sft.build_prompt)

SAVE_STEPS = 100
KEEP = 2
MANIFEST = "lora_resume.json"
REQUIRED = ["adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "scaler.pt", "rng_state.pth",
            "trainer_state.json"]
CHECKPOINT_RE = re.compile(r"checkpoint-(\d+)")  # temporary copies end in .tmp and do not match


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--init-adapter", help="continue from this LoRA adapter folder instead of a new one")
    ap.add_argument("--drive-dir", help="safe place for checkpoints and results")
    ap.add_argument("--max-steps", type=int, help="testing only")
    ap.add_argument("--stop-after-steps", type=int, help="testing only")
    return ap


def encode(tok, row, max_len):
    """Same as encode() inside train_sft.main(): loss on the solution (and end token) only."""
    p_ids = tok(build_prompt(tok, row["question"]), add_special_tokens=False)["input_ids"]
    a_ids = tok(row["solution"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[:max_len]
    labels = ([-100] * len(p_ids) + a_ids)[:max_len]
    return {"input_ids": ids, "labels": labels, "length": len(ids)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(ckpt, step, meta, required=REQUIRED):
    """Written last: a checkpoint without a correct manifest counts as unfinished."""
    ckpt = Path(ckpt)
    missing = [n for n in required if not (ckpt / n).is_file()]
    if missing:
        raise RuntimeError(f"STOP: checkpoint {ckpt.name} is missing {missing}")
    files = {p.relative_to(ckpt).as_posix(): sha256(p)
             for p in sorted(ckpt.rglob("*")) if p.is_file() and p.name != MANIFEST}
    (ckpt / MANIFEST).write_text(json.dumps({"step": step, "meta": meta, "files": files}, indent=1),
                                 encoding="utf-8")


def read_checkpoint(ckpt):
    """The manifest if every listed file is present and unchanged, else None."""
    ckpt = Path(ckpt)
    try:
        m = json.loads((ckpt / MANIFEST).read_text(encoding="utf-8"))
        if not m["files"] or any(sha256(ckpt / n) != h for n, h in m["files"].items()):
            return None
        return m
    except (OSError, ValueError, KeyError, TypeError):
        return None


def checkpoints(root):
    """[(step, path)] for folders named checkpoint-N, newest first."""
    root = Path(root)
    if not root.is_dir():
        return []
    found = [(int(m.group(1)), p) for p in root.iterdir() if p.is_dir() and (m := CHECKPOINT_RE.fullmatch(p.name))]
    return sorted(found, reverse=True)


def differences(old, new):
    out = []
    for key in sorted(set(old) | set(new)):
        if old.get(key) != new.get(key):
            out.append(f"  {key}: checkpoint has {old.get(key)!r}, this run has {new.get(key)!r}")
    return "\n".join(out)


def find_resume(roots, meta):
    """Newest complete checkpoint in any root, or None. Stops if it was made with other data or settings."""
    candidates = sorted((c for r in roots for c in checkpoints(r)), key=lambda c: c[0], reverse=True)
    for _, path in candidates:
        m = read_checkpoint(path)
        if m is None:
            print(f"ignoring unfinished checkpoint {path}")
            continue
        if m["meta"] != meta:
            raise SystemExit(f"STOP: cannot resume from {path}, it was made with different data or settings:\n"
                             f"{differences(m['meta'], meta)}\nUse the same settings, or rename that folder's parent "
                             f"to start again from the beginning.")
        return path
    return None


def copy_atomically(src, dst):
    """Copy a folder under a temporary name, then rename it, so a half copy never has the real name."""
    src, dst = Path(src), Path(dst)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, tmp)
    shutil.rmtree(dst, ignore_errors=True)
    os.rename(tmp, dst)


def mirror_checkpoint(src, root, keep=KEEP):
    src, root = Path(src), Path(root)
    copy_atomically(src, root / src.name)
    if read_checkpoint(root / src.name) is None:
        raise RuntimeError(f"the copy {root / src.name} does not match its manifest")
    complete = [p for _, p in checkpoints(root) if read_checkpoint(p) is not None]
    for old in complete[keep:]:
        shutil.rmtree(old, ignore_errors=True)


def next_setting(micro_bs, grad_accum):
    return {(8, 2): (4, 4), (4, 4): (2, 8)}.get((micro_bs, grad_accum))


def oom_message(micro_bs, grad_accum):
    nxt = next_setting(micro_bs, grad_accum)
    if nxt is None:
        return f"STOP: out of GPU memory even with micro-bs {micro_bs}, grad-accum {grad_accum}. Send me this log."
    return (f"STOP: out of GPU memory with micro-bs {micro_bs}, grad-accum {grad_accum}. Nothing was changed.\n"
            f"Try next: --micro-bs {nxt[0]} --grad-accum {nxt[1]}   (in the notebook: MICRO_BS = {nxt[0]}, "
            f"GRAD_ACCUM = {nxt[1]} in cell e)\n"
            f"Checkpoints made with the old setting are not resumed: rename that results folder first.")


def load_steps(path):
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    args = get_parser().parse_args()
    if args.micro_bs * args.grad_accum != 16:
        raise SystemExit(f"STOP: micro-bs x grad-accum must be 16, got {args.micro_bs} x {args.grad_accum}")

    import torch
    import transformers
    import peft
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
    from train_sft import ListDS, write_training_logs  # official classes and logs, unchanged

    t_start = time.time()
    out = Path(args.out)
    ckpt_root = out.with_name(out.name + "_ckpt")
    drive = Path(args.drive_dir) if args.drive_dir else None
    out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in open(args.train, encoding="utf-8")]  # already chosen and ordered: no shuffle
    meta = {
        "data_sha256": sha256(args.train), "n_rows": len(rows), "model": args.model, "epochs": args.epochs,
        "lr": args.lr, "rank": args.rank, "alpha": 2 * args.rank, "dropout": 0.0, "max_len": args.max_len,
        "micro_bs": args.micro_bs, "grad_accum": args.grad_accum, "max_steps": args.max_steps,
        "save_steps": SAVE_STEPS,
        "init_adapter_sha256": sha256(Path(args.init_adapter) / "adapter_model.safetensors") if args.init_adapter else None,
        "transformers": transformers.__version__, "peft": peft.__version__,
    }
    if drive and (drive / "DONE.json").exists():
        done = json.loads((drive / "DONE.json").read_text(encoding="utf-8"))
        if done["meta"] != meta:
            raise SystemExit(f"STOP: {drive} holds a finished run with different data or settings:\n"
                             f"{differences(done['meta'], meta)}")
        print(f"training is already complete: {drive / 'adapter'} (step {done['step']})")
        return

    resume = find_resume([ckpt_root] + ([drive / "checkpoints"] if drive else []), meta)
    if resume is not None and resume.parent != ckpt_root:  # bring the Drive copy back to the local disk
        shutil.rmtree(ckpt_root, ignore_errors=True)
        copy_atomically(resume, ckpt_root / resume.name)
        resume = ckpt_root / resume.name
    start_step = read_checkpoint(resume)["step"] if resume else 0
    step_log = out / "step_log.jsonl"
    step_log.unlink(missing_ok=True)
    if resume:
        if (resume / "step_log.jsonl").exists():
            shutil.copy(resume / "step_log.jsonl", step_log)
        print(f"Resuming from step {start_step} ({resume})")
    else:
        print("No complete checkpoint: starting from step 0")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    enc = [encode(tok, r, args.max_len) for r in rows]
    lens = [e["length"] for e in enc]
    seq_stats = dict(mean=sum(lens) / len(lens), max=max(lens),
                     truncated=sum(l >= args.max_len for l in lens), total_tokens=sum(lens))
    print("seq stats:", seq_stats)

    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), m), tok.pad_token_id)
        lab = torch.full((len(batch), m), -100)
        att = torch.zeros((len(batch), m), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            lab[i, :n] = torch.tensor(b["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    class SafeTrainer(Trainer):
        micro_losses = []

        def training_step(self, *a, **k):
            loss = super().training_step(*a, **k)
            value = float(loss)
            if not math.isfinite(value):
                raise SystemExit(f"STOP: the loss is {value} at step {self.state.global_step + 1}. "
                                 f"Nothing after step {self.state.global_step} was saved. Send me this log.")
            self.micro_losses.append(value)  # already divided for gradient accumulation
            return loss

    class Safety(TrainerCallback):
        def __init__(self):
            self.last = time.time()
            self.times = []

        def on_train_begin(self, a, state, control, **kwargs):
            if resume:  # prove that the trained adapter, not a fresh one, is in the model
                saved = load_file(str(resume / "adapter_model.safetensors"))
                now = get_peft_model_state_dict(trainer.model)
                if set(saved) != set(now) or any(not torch.equal(saved[k], now[k].cpu()) for k in saved):
                    raise SystemExit("STOP: the adapter was not restored from the checkpoint")
                if state.global_step != start_step:
                    raise SystemExit(f"STOP: resumed at step {state.global_step}, expected {start_step}")
                print(f"RESUME CHECK PASSED: step {state.global_step}, {len(saved)} adapter tensors match")
            self.last = time.time()

        def on_step_end(self, a, state, control, **kwargs):
            now = time.time()
            seconds, self.last = now - self.last, now
            loss = sum(trainer.micro_losses)
            trainer.micro_losses.clear()
            with open(step_log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": state.global_step, "loss": loss, "seconds": round(seconds, 2),
                                    "lr": trainer.lr_scheduler.get_last_lr()[0], "session_start": start_step}) + "\n")
            self.times.append(seconds)
            usual = self.times[1:] or self.times  # the first step of a session includes warm-up
            per_step = sum(usual) / len(usual)
            if state.global_step % 10 == 0 or len(self.times) <= 2 or state.global_step == state.max_steps:
                print(f"step {state.global_step}/{state.max_steps} | loss {loss:.4f} | {per_step:.1f} s/step | "
                      f"about {(state.max_steps - state.global_step) * per_step / 60:.0f} min left | "
                      f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            if args.stop_after_steps and args.stop_after_steps <= state.global_step < state.max_steps:
                control.should_training_stop = True
                control.should_save = True
            return control

        def on_save(self, a, state, control, **kwargs):
            ckpt = ckpt_root / f"checkpoint-{state.global_step}"
            if step_log.exists():
                shutil.copy(step_log, ckpt / "step_log.jsonl")
            write_manifest(ckpt, state.global_step, meta)
            if drive:
                try:
                    mirror_checkpoint(ckpt, drive / "checkpoints")
                    print(f"checkpoint {state.global_step} saved to {drive / 'checkpoints'}", flush=True)
                except Exception as e:  # a Drive hiccup must not kill hours of training
                    print(f"WARNING: could not copy checkpoint {state.global_step} to Drive: {e}", flush=True)
            self.last = time.time()

    try:
        dtype = torch.float16
        tf_ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        dtype_kw = "dtype" if tf_ver >= (4, 56) else "torch_dtype"
        warmup = {"warmup_steps": 0.03} if tf_ver >= (5, 0) else {"warmup_ratio": 0.03}
        model = AutoModelForCausalLM.from_pretrained(args.model, device_map={"": 0}, **{dtype_kw: dtype})
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        if args.init_adapter:
            model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(
                r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        for _, p in model.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()  # fp32 master weights for LoRA params
        model.print_trainable_parameters()

        extra = {"max_steps": args.max_steps} if args.max_steps else {}
        targs = TrainingArguments(
            output_dir=str(ckpt_root), per_device_train_batch_size=args.micro_bs,
            gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, num_train_epochs=args.epochs,
            lr_scheduler_type="cosine", logging_steps=25, save_strategy="steps", save_steps=SAVE_STEPS,
            save_total_limit=KEEP, **warmup, **extra,
            fp16=True, bf16=False, report_to=[], remove_unused_columns=False, dataloader_num_workers=0)
        trainer = SafeTrainer(model=model, args=targs, train_dataset=ListDS(enc), data_collator=collate,
                              callbacks=[Safety()])
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    except torch.cuda.OutOfMemoryError:
        print(oom_message(args.micro_bs, args.grad_accum), flush=True)
        sys.exit(3)

    step = trainer.state.global_step
    if step < trainer.state.max_steps:
        print(f"stopped on purpose at step {step} of {trainer.state.max_steps} (--stop-after-steps); "
              f"run again without it to continue")
        return

    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    steps = load_steps(step_log)
    # result.training_loss and result's timing cover only the last session, so use the step log for the whole run
    secs = sum(s["seconds"] for s in steps)
    train_loss = sum(s["loss"] for s in steps) / max(1, len(steps))
    m = dict(model=args.model, n=len(enc), epochs=args.epochs, seconds=secs, train_loss=train_loss,
             tokens_per_s=seq_stats["total_tokens"] * args.epochs / max(secs, 1e-9), seq_stats=seq_stats,
             gpu=torch.cuda.get_device_name(0), dtype=str(dtype), global_step=step,
             sessions=len({s["session_start"] for s in steps}), steps_logged=len(steps),
             last_session_train_loss=result.training_loss, data_sha256=meta["data_sha256"],
             peak_allocated_gb=torch.cuda.max_memory_allocated() / 2**30)
    (out / "train_metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps(m, indent=1))
    logs = write_training_logs(str(out), args, trainer, t_start,
                               {"train_loss": train_loss, "train_seconds_all_sessions": secs,
                                "sessions": m["sessions"], "data_sha256": meta["data_sha256"]})
    print("training logs written to", logs)

    if drive:
        copy_atomically(out / "adapter", drive / "adapter")
        copy_atomically(logs, drive / "logs")
        for name in ("train_metrics.json", "step_log.jsonl"):
            shutil.copy(out / name, drive / name)
        done = {"meta": meta, "step": step, "adapter_sha256": sha256(out / "adapter" / "adapter_model.safetensors")}
        (drive / "DONE.json").write_text(json.dumps(done, indent=1), encoding="utf-8")  # written last
        print(f"adapter and logs saved to {drive}")
    print("TRAINING COMPLETE")


if __name__ == "__main__":
    main()
