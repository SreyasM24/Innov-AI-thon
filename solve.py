"""python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

--mode one: a single answer. vote: most common of several answers.
--mode refine: the model checks and rewrites its own draft (same number of generations as vote).
"""
import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

from eval.score import extract, normalise, read_jsonl

MAX_NEW_TOKENS = 1024
MAX_PROMPT_TOKENS = 3072
SYSTEM = ("Solve the puzzle. Write short sections: Facts, Steps, Check. "
          "End with one line 'ANSWER: <answer>' containing only the answer.")
REFINE = ("{question}\n\nHere is a draft solution:\n{draft}\n\nCheck the draft against every clue. "
          "If it is right, keep its answer. If it is wrong, solve the puzzle again. End with the ANSWER line.")


def messages(question):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]


def weights_info(weights_dir):
    """Parameter count and SHA-256 of every weight file, without loading the model."""
    from safetensors import safe_open
    # Tied embeddings count once (rulebook section 4), but some checkpoints store the copy.
    tied = json.loads((Path(weights_dir) / "config.json").read_text()).get("tie_word_embeddings", False)
    parameters, hashes = 0, {}
    for path in sorted(Path(weights_dir).glob("*.safetensors")):
        with safe_open(path, framework="pt") as f:
            parameters += sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys() if not (tied and k == "lm_head.weight"))
        with open(path, "rb") as f:
            hashes[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    if not hashes:
        raise SystemExit(f"no .safetensors files in {weights_dir}")
    return {"parameters": parameters, "sha256": hashes}


def load(weights_dir, thinking):
    """Return generate(list of chats, temperature, seed) -> [(text, token count)]."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(weights_dir, padding_side="left")

    def prompts(chats):
        return [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=thinking) for c in chats]

    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        import torch
        from transformers import AutoModelForCausalLM
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(weights_dir, dtype="auto").to(device).eval()

        def generate(chats, temperature, seed):
            torch.manual_seed(seed)
            batch = tok(prompts(chats), return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.8, "top_k": 20} if temperature else \
                       {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
            with torch.inference_mode():
                out = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tok.pad_token_id, **sampling)
            new = out[:, batch["input_ids"].shape[1]:]
            return [(tok.decode(row, skip_special_tokens=True), int((row != tok.pad_token_id).sum())) for row in new]
        return generate

    llm = LLM(model=str(weights_dir), max_model_len=MAX_PROMPT_TOKENS + MAX_NEW_TOKENS, gpu_memory_utilization=0.9)

    def generate(chats, temperature, seed):
        params = SamplingParams(max_tokens=MAX_NEW_TOKENS, temperature=temperature, top_p=0.8 if temperature else 1.0,
                                top_k=20 if temperature else -1, seed=seed)
        return [(o.outputs[0].text, len(o.outputs[0].token_ids)) for o in llm.generate(prompts(chats), params)]
    return generate


def choose(texts, mode):
    """The final answer from one puzzle's generations, oldest first."""
    answers = [a for a in map(extract, texts) if a and normalise(a)]
    if not answers:
        return ""
    if mode == "refine":
        return answers[-1]
    winner = Counter(map(normalise, answers)).most_common(1)[0][0]
    return next(a for a in answers if normalise(a) == winner)


def write_outputs(out_dir, puzzles, texts, generations, info, mode):
    with open(out_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])  # shortcut: guessed column names, match the official validator once we have it
        w.writerows([p["id"], choose(texts[p["id"]], mode)] for p in puzzles)
    with open(out_dir / "generations.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(g, ensure_ascii=False) + "\n" for g in generations)
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))


def run(puzzles, generate, out_dir, info, mode, samples, batch, deadline):
    """Round 0 answers everything once; later rounds run only while time remains."""
    texts, generations, slowest = {p["id"]: [] for p in puzzles}, [], 0.0
    write_outputs(out_dir, puzzles, texts, generations, info, mode)
    for rnd in range(1 if mode == "one" else samples):
        for i in range(0, len(puzzles), batch):
            started = time.monotonic()
            if started + 1.5 * slowest > deadline:
                print(f"time limit: stopped in round {rnd} at puzzle {i}")
                write_outputs(out_dir, puzzles, texts, generations, info, mode)
                return
            part = puzzles[i:i + batch]
            chats = [messages(REFINE.format(question=p["question"], draft=texts[p["id"]][-1]) if mode == "refine" and rnd else p["question"]) for p in part]
            for p, (text, tokens) in zip(part, generate(chats, 0.7 if mode == "vote" and rnd else 0.0, rnd)):
                texts[p["id"]].append(text)
                generations.append({"id": p["id"], "round": rnd, "tokens": tokens, "text": text})
            slowest = max(slowest, time.monotonic() - started)
            write_outputs(out_dir, puzzles, texts, generations, info, mode)
            print(f"round {rnd}: {min(i + batch, len(puzzles))}/{len(puzzles)}", flush=True)


if __name__ == "__main__":
    start = time.monotonic()
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--mode", choices=["one", "vote", "refine"], default="vote")
    ap.add_argument("--samples", type=int, default=3, help="generations per puzzle for vote and refine")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--minutes", type=float, default=100, help="stop here; the organisers give 0 above 120")
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    info = weights_info(args.weights_dir)
    if info["parameters"] > 2_000_000_000:
        raise SystemExit(f"{info['parameters']:,} parameters is over the 2B limit")
    run(read_jsonl(args.input), load(args.weights_dir, args.thinking), out, info, args.mode, args.samples, args.batch, start + args.minutes * 60)
