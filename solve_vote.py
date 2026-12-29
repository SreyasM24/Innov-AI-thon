import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from decimal import Decimal

sys.modules["torchao"] = None

import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_NEW_TOKENS = 1024
THINK_TOKENS = 1000
SUFFIX = "\n\nANSWER:"
BATCH = 48
LOOP_REPEATS = 4
SLICES = 8
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")

SOLVERS = [("H1", "adapter_h1", False, 45), ("H2", "adapter_h2", False, 70), ("base", None, True, 110)]

ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(text):
    found = ANSWER_RE.findall(text or "")
    answer = (found[-1].strip().splitlines() or [""])[0].strip() if found else ""
    nested = NESTED_RE.match(answer)
    while nested:
        answer = nested.group(1).strip()
        nested = NESTED_RE.match(answer)
    return answer[:64]


def vote_key(answer):
    s = re.sub(r"[\u200b-\u200d\u2060\ufeff]", "", answer or "")
    s = re.sub(r"[\u2013\u2014\u2212]", "-", s).strip().strip("*`\"' ").lower()
    s = re.sub(r"[\s.。,;:!*`\"']+$", "", s)
    number = re.fullmatch(r"(?:₹|rs\.?|inr)?\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*(?:%|°|[a-z][a-z ./]*)?", s)
    if number and len(s) <= 25:
        return str(Decimal(number.group(1).replace(",", "")).quantize(Decimal("0.01")).normalize() + 0)
    clock = re.fullmatch(r"(\d{1,2}):(\d{2})", s)
    if clock:
        return f"{int(clock.group(1)):02d}:{clock.group(2)}"
    return re.sub(r"[\s\-_]+", "", re.sub(r"^(?:a|an|the)\s+(?=\S{2,})", "", s))


def decide(h1, h2, base):
    if vote_key(h1) and vote_key(h1) == vote_key(h2):
        return h1
    return base or h1 or h2


def is_looping(text):
    lines = [x.strip() for x in text.splitlines()[:-1] if len(x.strip()) >= 20]
    return bool(lines) and max(Counter(lines).values()) >= LOOP_REPEATS


def load_model(weights_dir, device):
    base_dir = os.path.join(weights_dir, "base")
    tok = AutoTokenizer.from_pretrained(base_dir)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(base_dir, device_map={"": device}, **{dtype_kw: dtype})
    adapters = [(name, os.path.join(weights_dir, folder)) for name, folder, *_ in SOLVERS if folder]
    model = PeftModel.from_pretrained(model, adapters[0][1], adapter_name=adapters[0][0])
    for name, folder in adapters[1:]:
        model.load_adapter(folder, adapter_name=name)
    return tok, model.eval()


def build_prompt(tok, question):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def strip_pad(tok, ids):
    return [t for t in ids if t != tok.pad_token_id]


@torch.no_grad()
def continue_batch(tok, model, seqs, max_new_tokens):
    enc = tok.pad({"input_ids": seqs}, return_tensors="pt").to(model.device)
    gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return [strip_pad(tok, g) for g in gen[:, enc["input_ids"].shape[1]:].tolist()]


def advance(tok, model, prompts, outs, may_force):
    limit = THINK_TOKENS if may_force else MAX_NEW_TOKENS
    step = limit // SLICES
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    new = continue_batch(tok, model, [p + o for p, o in zip(prompts, outs)], step)
    outs = [o + n for o, n in zip(outs, new)]
    texts = [tok.decode(o, skip_special_tokens=True) for o in outs]
    ended = [len(n) < step or n[-1] in eos or len(o) >= limit or is_looping(t) for n, o, t in zip(new, outs, texts)]
    empty = [i for i, t in enumerate(texts) if ended[i] and not extract_answer(t)]
    if may_force and empty:
        suffix = tok(SUFFIX, add_special_tokens=False)["input_ids"]
        for i in empty:
            outs[i] = [t for t in outs[i] if t not in tok.all_special_ids] + suffix
        forced = continue_batch(tok, model, [prompts[i] + outs[i] for i in empty],
                                MAX_NEW_TOKENS - THINK_TOKENS - len(suffix))
        for i, n in zip(empty, forced):
            outs[i] = outs[i] + n
    return outs, ended


def run_shard(name, device, tok, model, rows, may_force, deadline, texts, tokens):
    batch, done, start = BATCH, 0, time.time()
    waiting = [(r["id"], tok(build_prompt(tok, r["question"]))["input_ids"], []) for r in rows]
    active = []
    while True:
        if time.time() <= deadline:
            free = batch - len(active)
            active, waiting = active + waiting[:free], waiting[free:]
        if not active:
            break
        ids, prompts, outs = zip(*active)
        try:
            outs, ended = advance(tok, model, prompts, outs, may_force)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            active, waiting = active[:batch], active[batch:] + waiting
            print(f"[{name}] out of GPU memory, batch size is now {batch}", flush=True)
            continue
        active = []
        for i, p, o, end in zip(ids, prompts, outs, ended):
            if end:
                texts[i], tokens[i] = tok.decode(o, skip_special_tokens=True), len(o)
                done += 1
            else:
                active.append((i, p, o))
        print(f"[{name}] {device}: {done}/{len(rows)} done, {time.time() - start:.0f}s", flush=True)
    if waiting:
        print(f"[{name}] TIME LIMIT: {len(waiting)} puzzles left without this vote", flush=True)


def run_solver(name, adapter, models, rows, may_force, deadline):
    texts, tokens = {}, {}

    def shard(k, device, tok, model):
        if adapter:
            model.set_adapter(name)
        with nullcontext() if adapter else model.disable_adapter():
            run_shard(name, device, tok, model, rows[k::len(models)], may_force, deadline, texts, tokens)

    with ThreadPoolExecutor(len(models)) as pool:
        for job in [pool.submit(shard, k, *m) for k, m in enumerate(models)]:
            job.result()
    return texts, tokens


def weight_hashes(folder):
    out = {}
    for p in sorted(glob.glob(os.path.join(folder, "**", "*"), recursive=True)):
        if p.endswith((".safetensors", ".bin", ".pt", ".gguf")):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 24), b""):
                    h.update(chunk)
            out[os.path.relpath(p, folder)] = h.hexdigest()
    return out


def main(t0=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    args, _ = ap.parse_known_args()
    t0 = t0 or time.time()
    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    by_length = sorted(rows, key=lambda r: len(r["question"]))
    devices = list(range(torch.cuda.device_count())) or ["cpu"]
    models = [(d, *load_model(args.weights_dir, d)) for d in devices]
    n_params = sum(p.numel() for p in models[0][2].parameters())

    texts, tokens, seconds = {}, {}, {}
    for name, folder, may_force, stop_minute in SOLVERS:
        started = time.time()
        todo = by_length
        if name == "base":
            agreed = {r["id"] for r in rows
                      if (k := vote_key(extract_answer(texts["H1"].get(r["id"]))))
                      and k == vote_key(extract_answer(texts["H2"].get(r["id"])))}
            todo = [r for r in by_length if r["id"] not in agreed]
            todo.sort(key=lambda r: any(extract_answer(texts[s].get(r["id"])) for s in ("H1", "H2")))
            print(f"H1 and H2 agree on {len(agreed)} of {len(rows)} puzzles", flush=True)
        texts[name], tokens[name] = run_solver(name, folder, models, todo, may_force, t0 + stop_minute * 60)
        seconds[name] = round(time.time() - started, 1)

    os.makedirs(args.output_dir, exist_ok=True)
    answers = {r["id"]: decide(*(extract_answer(texts[s].get(r["id"])) for s in ("H1", "H2", "base"))) for r in rows}
    with open(os.path.join(args.output_dir, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["id", "answer"]] + [[r["id"], answers[r["id"]]] for r in rows])
    with open(os.path.join(args.output_dir, "generations.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            for sample, (name, *_) in enumerate(SOLVERS):
                if r["id"] in texts[name]:
                    f.write(json.dumps({"id": r["id"], "sample": sample, "n_tokens": tokens[name][r["id"]],
                                        "text": texts[name][r["id"]], "solver": name}, ensure_ascii=False) + "\n")
    total = sum(sum(t.values()) for t in tokens.values())
    info = {"n_params": n_params, "engine": "Transformers", "n_puzzles": len(rows), "n_answered": sum(map(bool, answers.values())),
            "mean_generated_tokens": total / max(1, len(rows)), "seconds": seconds,
            "gpus": [torch.cuda.get_device_name(d) for d in devices if d != "cpu"],
            "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
            "wall_seconds": round(time.time() - t0, 1), "weight_sha256": weight_hashes(args.weights_dir)}
    with open(os.path.join(args.output_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print(f"parameters: {n_params:,} (limit 2,000,000,000)")
    print(f"wrote {len(rows)} answers, {info['n_answered']} not empty, mean {info['mean_generated_tokens']:.0f} tokens "
          f"per puzzle, {info['wall_seconds']:.0f}s in total {seconds}", flush=True)


if __name__ == "__main__":
    main()
