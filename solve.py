"""Two LoRA adapters and several answers of plain Qwen vote on every puzzle. Uses vLLM, on one GPU.

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

weights/base        Qwen3-1.7B, unchanged
weights/adapter_h1  LoRA trained from Qwen on official puzzles and our own harder ones
weights/adapter_h2  LoRA trained on the same puzzles, continued from an adapter trained on official puzzles

Qwen is loaded once and both adapters stay unmerged. solve_vote.py must be next to this file.

1. Both adapters answer every puzzle. If they agree, that answer is final.
2. Plain Qwen answers the other puzzles in rounds, each time with another random seed. Every answer is one vote.
   A puzzle is finished once its leading answer is LEAD votes ahead.
3. Rounds go on until MAX_TRIES, or until the next one might not fit in the time limit.

vLLM (the organisers run 0.32) works in its own process, which saves the output files after every step. If it fails or
hangs before the first round of plain Qwen is saved, solve_vote.py answers with Transformers in the time that is left.
"""
import argparse
import csv
import glob
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1")  # the final run is offline

import solve_vote
from solve_vote import (LOOP_REPEATS, MAX_NEW_TOKENS, SOLVERS, SUFFIX, THINK_TOKENS, build_prompt,
                        extract_answer, vote_key, weight_hashes)

ADAPTERS = {name: folder for name, folder, *_ in SOLVERS if folder}
STOP_MINUTE = {"adapters": 70, "base": 108, "forced": 110}  # unfinished answers are dropped then (limit: 120 in total)
MAX_TRIES = 8   # rounds of plain Qwen
LEAD = 2
# The vLLM process is stopped if it has not loaded the model, saved the adapters' answers or finished by these minutes
LOAD_MINUTE, ADAPTER_MINUTE, END_MINUTE = 15, 73, 114
LAST_FALLBACK_MINUTE = 100  # later, solve_vote.py could not load the model and answer anything in time


def load_engine(weights_dir, max_model_len):
    from vllm import LLM
    # float16 because the T4 has no bfloat16; the same type everywhere keeps our Kaggle results comparable
    return LLM(os.path.join(weights_dir, "base"), dtype="float16", max_model_len=max_model_len, max_num_seqs=128,
               gpu_memory_utilization=0.9, enable_lora=True, max_loras=len(ADAPTERS), max_lora_rank=16)


def generate(engine, jobs, deadline, label, sampling=lambda key: {"temperature": 0}):
    """jobs: {key: (prompt tokens, max new tokens, LoRARequest or None)}. Greedy by default. Returns {key: new tokens}."""
    from vllm import SamplingParams
    from vllm.sampling_params import RepetitionDetectionParams, RequestOutputKind
    start = shown = time.time()
    # stops a text whose last 8 to 100 tokens repeat LOOP_REPEATS times in a row
    loop = RepetitionDetectionParams(min_pattern_size=8, max_pattern_size=100, min_count=LOOP_REPEATS)
    keys, out = {}, {}
    for n, (key, (prompt, limit, lora)) in enumerate(jobs.items()):
        keys[f"{label}-{n}"] = key
        engine.add_request(f"{label}-{n}", {"prompt_token_ids": prompt},
                           SamplingParams(**sampling(key), max_tokens=limit, repetition_detection=loop, detokenize=False,
                                          output_kind=RequestOutputKind.FINAL_ONLY), lora_request=lora)
    while engine.has_unfinished_requests():
        if time.time() > deadline:
            left = [r for r, key in keys.items() if key not in out]
            engine.abort_request(left)
            print(f"[{label}] TIME LIMIT: {len(left)} answers dropped", flush=True)
            break
        for r in engine.step():
            if r.finished and r.request_id in keys:
                out[keys[r.request_id]] = list(r.outputs[0].token_ids)
        if time.time() - shown > 20:
            shown = time.time()
            print(f"[{label}] {len(out)}/{len(jobs)} done, {shown - start:.0f}s", flush=True)
    print(f"[{label}] {len(out)}/{len(jobs)} done, {time.time() - start:.0f}s", flush=True)
    return out


def leader(answers):
    """The answer with the most votes and its lead over the second. answers: both adapters, then Qwen's tries."""
    votes = Counter(k for k in map(vote_key, answers) if k)
    if not votes:
        return "", 0
    ranked = votes.most_common(2)
    tied = {k for k, n in votes.items() if n == ranked[0][1]}
    first = next(a for a in answers[2:] + answers[:2] if vote_key(a) in tied)  # on a tie Qwen's earliest answer wins
    return first, ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0)


def run_vote(engine, tok, prompts, loras, t0, save=lambda tokens, answers, seconds: None):
    """prompts: {puzzle id: prompt tokens}. Calls save after every step. Returns {solver: {puzzle id: generated tokens}}, {puzzle id: answer}, seconds."""
    deadline = {k: t0 + 60 * m for k, m in STOP_MINUTE.items()}
    answer = lambda ids: extract_answer(tok.decode(ids, skip_special_tokens=True)) if ids else ""
    started = time.time()
    got = generate(engine, {(s, i): (p, MAX_NEW_TOKENS, loras[s]) for i, p in prompts.items() for s in loras},
                   deadline["adapters"], "+".join(loras))
    tokens = {s: {i: got[s, i] for i in prompts if (s, i) in got} for s in loras}
    seconds = {"+".join(loras): round(time.time() - started, 1)}

    votes = {i: [answer(tokens[s].get(i)) for s in loras] for i in prompts}
    best = lambda: {i: leader(v)[0] for i, v in votes.items()}
    save(tokens, best(), seconds)
    todo = [i for i, (a, b) in votes.items() if not vote_key(a) or vote_key(a) != vote_key(b)]
    todo.sort(key=lambda i: any(votes[i]))  # puzzles nobody has answered go first
    print(f"H1 and H2 agree on {len(prompts) - len(todo)} of {len(prompts)} puzzles", flush=True)
    suffix = tok(SUFFIX, add_special_tokens=False)["input_ids"]
    special = set(tok.all_special_ids)  # without the end-of-turn token, the model continues its own reasoning
    for k in range(1, MAX_TRIES + 1):
        started = time.time()
        # Qwen's own recommended settings without thinking; the seed makes every try repeatable
        sampling = lambda key: {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": k}
        base = generate(engine, {i: (prompts[i], THINK_TOKENS, None) for i in todo}, deadline["base"], f"Qwen {k}", sampling)
        cut = {i: [t for t in ids if t not in special] + suffix for i, ids in base.items() if not answer(ids)}
        forced = generate(engine, {i: (prompts[i] + ids, MAX_NEW_TOKENS - THINK_TOKENS - len(suffix), None)
                                   for i, ids in cut.items()}, deadline["forced"], f"forced {k}", sampling)
        base.update({i: cut[i] + ids for i, ids in forced.items()})
        tokens[f"Qwen {k}"] = base
        for i, ids in base.items():
            votes[i].append(answer(ids))
        todo = [i for i in todo if leader(votes[i])[1] < LEAD]
        took = time.time() - started
        seconds[f"Qwen {k}"] = round(took, 1)
        save(tokens, best(), seconds)
        if not todo or time.time() + took > deadline["base"]:
            print(f"stopped after {k} Qwen tries, {(time.time() - t0) / 60:.0f} minutes", flush=True)
            break
    return tokens, best(), seconds


def count_parameters(folder):
    """Qwen + both adapters, read from the weight files."""
    import math
    from safetensors import safe_open
    with open(os.path.join(folder, "base", "config.json"), encoding="utf-8") as f:
        tied = json.load(f).get("tie_word_embeddings", False)
    total = 0
    for path in glob.glob(os.path.join(folder, "**", "*.safetensors"), recursive=True):
        with safe_open(path, "pt") as f:  # Qwen's files repeat the tied embedding as lm_head; the rules count it once
            total += sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys() if not (tied and k == "lm_head.weight"))
    return total


def write_file(path, write):
    """Replaces the file in one step, so that a stopped process never leaves half a file."""
    with open(path + ".tmp", "w", newline="", encoding="utf-8") as f:
        write(f)
    os.replace(path + ".tmp", path)


def vllm_worker(args, t0):
    """Answers all puzzles with vLLM. Runs in its own process."""
    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(args.weights_dir, "base"))
    prompts = {r["id"]: tok(build_prompt(tok, r["question"]))["input_ids"] for r in rows}
    # the organisers allow writing only to the output folder, but vLLM and torch keep caches in the home folder
    cache = os.path.abspath(os.path.join(args.output_dir, "cache"))
    os.environ.update(VLLM_CACHE_ROOT=cache, VLLM_CONFIG_ROOT=cache, XDG_CACHE_HOME=cache, TRITON_CACHE_DIR=cache)
    engine = load_engine(args.weights_dir, max(map(len, prompts.values())) + MAX_NEW_TOKENS).llm_engine
    import torch
    import transformers
    import vllm
    from vllm.lora.request import LoRARequest
    loras = {name: LoRARequest(name, n, os.path.abspath(os.path.join(args.weights_dir, folder)))
             for n, (name, folder) in enumerate(ADAPTERS.items(), 1)}
    n_params, hashes = count_parameters(args.weights_dir), weight_hashes(args.weights_dir)
    out = lambda name: os.path.join(args.output_dir, name)

    def save(tokens, answers, seconds):
        def generations(f):
            for r in rows:
                for sample, (name, ids) in enumerate(tokens.items()):
                    if r["id"] in ids:
                        f.write(json.dumps({"id": r["id"], "sample": sample, "n_tokens": len(ids[r["id"]]),
                                            "text": tok.decode(ids[r["id"]], skip_special_tokens=True), "solver": name},
                                           ensure_ascii=False) + "\n")
        info = {"n_params": n_params, "engine": "vLLM", "n_puzzles": len(rows), "n_answered": sum(map(bool, answers.values())),
                "mean_generated_tokens": sum(len(x) for d in tokens.values() for x in d.values()) / max(1, len(rows)),
                "seconds": seconds, "gpus": [torch.cuda.get_device_name(0)], "torch": torch.__version__,
                "transformers": transformers.__version__, "vllm": vllm.__version__, "python": platform.python_version(),
                "weight_sha256": hashes, "wall_seconds": round(time.time() - t0, 1)}
        # generations first: every answer in predictions.csv needs its generation; run_info.json last: it reports the progress
        write_file(out("generations.jsonl"), generations)
        write_file(out("predictions.csv"), lambda f: csv.writer(f).writerows(
            [["id", "answer"]] + [[r["id"], answers.get(r["id"], "")] for r in rows]))
        write_file(out("run_info.json"), lambda f: json.dump(info, f, indent=1))
        return info

    save({}, {}, {})
    print(f"model loaded in {time.time() - t0:.0f}s", flush=True)
    info = save(*run_vote(engine, tok, prompts, loras, t0, save))
    print(f"parameters: {n_params:,} (limit 2,000,000,000)")
    print(f"wrote {len(rows)} answers, {info['n_answered']} not empty, mean {info['mean_generated_tokens']:.0f} tokens "
          f"per puzzle, {info['wall_seconds']:.0f}s in total {info['seconds']}", flush=True)


def steps_saved(output_dir, t0):
    """Steps the vLLM process has saved in this run: -1 = model not loaded, 0 = loaded, 1 = adapters, 2 = first Qwen round, ..."""
    path = os.path.join(output_dir, "run_info.json")
    if not os.path.exists(path) or os.path.getmtime(path) < t0 - 2:  # an older run; 2 s for coarse file times
        return -1
    with open(path, encoding="utf-8") as f:
        return len(json.load(f)["seconds"])


def supervise(command, output_dir, t0):
    """Runs the vLLM process and stops it if it hangs. Returns the number of saved steps."""
    job = subprocess.Popen(command, start_new_session=True)
    while job.poll() is None:
        time.sleep(1)
        minute, steps = (time.time() - t0) / 60, steps_saved(output_dir, t0)
        if minute > (LOAD_MINUTE if steps < 0 else ADAPTER_MINUTE if steps < 1 else END_MINUTE):
            print(f"vLLM stopped after {minute:.0f} minutes", flush=True)
            break
    try:
        os.killpg(job.pid, signal.SIGKILL)  # also ends vLLM's helper process, which frees the GPU
    except ProcessLookupError:
        pass
    if job.wait():
        print(f"vLLM failed, exit code {job.returncode}", flush=True)
    return steps_saved(output_dir, t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--vllm-worker", type=float, help=argparse.SUPPRESS)  # start time; used by this script only
    args, _ = ap.parse_known_args()
    if args.vllm_worker:
        return vllm_worker(args, args.vllm_worker)
    t0 = time.time()
    os.makedirs(args.output_dir, exist_ok=True)
    steps = supervise([sys.executable, os.path.abspath(__file__), "--input", args.input, "--output-dir", args.output_dir,
                       "--weights-dir", args.weights_dir, "--vllm-worker", repr(t0)], args.output_dir, t0)
    shutil.rmtree(os.path.join(args.output_dir, "cache"), ignore_errors=True)
    if steps < 2 and time.time() - t0 < LAST_FALLBACK_MINUTE * 60:
        print("using Transformers instead of vLLM", flush=True)
        solve_vote.main(t0)


if __name__ == "__main__":  # vLLM starts a second process that imports this file, so this guard is required
    main()
