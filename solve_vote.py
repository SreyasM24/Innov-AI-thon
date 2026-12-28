"""Small Brain, Big Reasoning: three solvers, one vote. solve.py uses this program when vLLM does not work.

    python solve_vote.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

weights/base        Qwen3-1.7B, unchanged
weights/adapter_h1  LoRA trained from Qwen on official puzzles and our own harder ones
weights/adapter_h2  LoRA trained on the same puzzles, continued from an adapter trained on official puzzles

Qwen is loaded once. Both adapters stay separate from it (unmerged, as the organisers asked) and are switched on in turn,
so the total is one Qwen plus two small adapters.

1. H1 and H2 answer every puzzle. If they agree, that answer has two of three votes and is final.
2. The unchanged model answers the rest. If it has no answer after THINK_TOKENS, or repeats itself, the fixed text
   SUFFIX is added and the same model writes the answer (approved by the organisers).
3. Two equal answers win. Otherwise the unchanged model's answer is used, because it is best on new puzzle types.

The code never reads a puzzle: it only passes it to the model and compares the models' own final answers.
Built on the official solve.py and on the forced-answer step of solve_forced.py.
"""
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

sys.modules["torchao"] = None  # unused here, and some peft versions crash when an old torchao is installed

import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_NEW_TOKENS = 1024       # limit for one generation
THINK_TOKENS = 1000         # reasoning budget of a solver that may be forced to answer
SUFFIX = "\n\nANSWER:"      # always the same text; the model writes what follows
BATCH = 48                  # halved automatically when GPU memory runs out
LOOP_REPEATS = 4            # stop a sequence once one reasoning line repeats this often
SLICES = 8                  # a generation runs in this many parts; after each, finished puzzles make room for new ones
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")

# name, adapter folder, may be forced to answer, minute after which no new batch starts (limit: 120 in total).
# If time runs short, the unanswered puzzles simply have fewer votes; the files are always written.
SOLVERS = [("H1", "adapter_h1", False, 45), ("H2", "adapter_h2", False, 70), ("base", None, True, 110)]

# Same rule as the official scorer: the text after the last "ANSWER:".
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(text):
    found = ANSWER_RE.findall(text or "")
    answer = (found[-1].strip().splitlines() or [""])[0].strip() if found else ""  # "ANSWER: " alone = no answer
    nested = NESTED_RE.match(answer)
    while nested:  # "Final Answer: ANSWER: X" -> X
        answer = nested.group(1).strip()
        nested = NESTED_RE.match(answer)
    return answer[:64]  # the validator rejects longer answers


def vote_key(answer):
    """Bring equal answers to one form, so that '13 km', '**13**' and '13.0' count as the same vote."""
    s = re.sub(r"[\u200b-\u200d\u2060\ufeff]", "", answer or "")
    s = re.sub(r"[\u2013\u2014\u2212]", "-", s).strip().strip("*`\"' ").lower()
    s = re.sub(r"[\s.。,;:!*`\"']+$", "", s)
    number = re.fullmatch(r"(?:₹|rs\.?|inr)?\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*(?:%|°|[a-z][a-z ./]*)?", s)
    if number and len(s) <= 25:  # Decimal's quantize crashes above 26 digits; longer ones compare as text
        return str(Decimal(number.group(1).replace(",", "")).quantize(Decimal("0.01")).normalize() + 0)
    clock = re.fullmatch(r"(\d{1,2}):(\d{2})", s)
    if clock:
        return f"{int(clock.group(1)):02d}:{clock.group(2)}"
    return re.sub(r"[\s\-_]+", "", re.sub(r"^(?:a|an|the)\s+(?=\S{2,})", "", s))


def decide(h1, h2, base):
    """Majority of three. No majority: the unchanged model, then H1, then H2."""
    if vote_key(h1) and vote_key(h1) == vote_key(h2):
        return h1
    return base or h1 or h2  # if base equals H1 or H2, that pair is the majority as well


def is_looping(text):
    lines = [x.strip() for x in text.splitlines()[:-1] if len(x.strip()) >= 20]
    return bool(lines) and max(Counter(lines).values()) >= LOOP_REPEATS


def load_model(weights_dir, device):
    """One Qwen with every adapter of SOLVERS attached, never merged into its weights."""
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
    """Greedy continuation of token lists of any length. Returns only the new tokens."""
    enc = tok.pad({"input_ids": seqs}, return_tensors="pt").to(model.device)
    gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return [strip_pad(tok, g) for g in gen[:, enc["input_ids"].shape[1]:].tolist()]


def advance(tok, model, prompts, outs, may_force):
    """Give every sequence its next slice. Returns the longer outputs and whether each one is finished."""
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
        for i in empty:  # without the end-of-turn token, the model continues its own reasoning
            outs[i] = [t for t in outs[i] if t not in tok.all_special_ids] + suffix
        forced = continue_batch(tok, model, [prompts[i] + outs[i] for i in empty],
                                MAX_NEW_TOKENS - THINK_TOKENS - len(suffix))
        for i, n in zip(empty, forced):
            outs[i] = outs[i] + n
    return outs, ended


def run_shard(name, device, tok, model, rows, may_force, deadline, texts, tokens):
    batch, done, start = BATCH, 0, time.time()
    waiting = [(r["id"], tok(build_prompt(tok, r["question"]))["input_ids"], []) for r in rows]
    active = []  # (id, prompt tokens, tokens generated so far)
    while True:
        if time.time() <= deadline:  # later, the running puzzles still finish but no new ones start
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
    """One solver answers all rows, split over the visible GPUs. Returns {id: text}, {id: tokens}."""
    texts, tokens = {}, {}

    def shard(k, device, tok, model):
        if adapter:
            model.set_adapter(name)
        with nullcontext() if adapter else model.disable_adapter():  # without adapters it is the unchanged Qwen
            run_shard(name, device, tok, model, rows[k::len(models)], may_force, deadline, texts, tokens)

    with ThreadPoolExecutor(len(models)) as pool:
        for job in [pool.submit(shard, k, *m) for k, m in enumerate(models)]:
            job.result()
    return texts, tokens


def weight_hashes(folder):
    """SHA-256 of every weight file. Must match the hashes in the submission form."""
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
    """t0: when the run started, if solve.py has already used some of the time."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    args, _ = ap.parse_known_args()
    t0 = t0 or time.time()
    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    by_length = sorted(rows, key=lambda r: len(r["question"]))  # similar lengths together: less padding
    devices = list(range(torch.cuda.device_count())) or ["cpu"]
    models = [(d, *load_model(args.weights_dir, d)) for d in devices]
    n_params = sum(p.numel() for p in models[0][2].parameters())  # Qwen + both adapters

    texts, tokens, seconds = {}, {}, {}
    for name, folder, may_force, stop_minute in SOLVERS:
        started = time.time()
        todo = by_length
        if name == "base":  # H1 and H2 already decide the puzzles on which they agree
            agreed = {r["id"] for r in rows
                      if (k := vote_key(extract_answer(texts["H1"].get(r["id"]))))
                      and k == vote_key(extract_answer(texts["H2"].get(r["id"])))}
            todo = [r for r in by_length if r["id"] not in agreed]
            # puzzles nobody has answered go first, so that running out of time leaves as few blanks as possible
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
