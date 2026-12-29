import json, random, sys
from prompt import build_prompt

QUESTIONS = 4500


def pick(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    ids = random.Random(42).sample(range(len(rows)), QUESTIONS)
    return [{"id": f"gsm8k-{i}", "question": rows[i]["question"].strip(),
             "answer": rows[i]["answer"].split("####")[1].strip().replace(",", "")} for i in ids]


if __name__ == "__main__":
    base, source, out, shard, n = *sys.argv[1:4], int(sys.argv[4]), int(sys.argv[5])
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(base)
    rows = pick(source)[shard::n]
    llm = LLM(base, dtype="float16", max_model_len=2048, max_num_seqs=128, gpu_memory_utilization=0.9)
    prompts = [{"prompt_token_ids": tok(build_prompt(tok, r["question"]), add_special_tokens=False)["input_ids"]} for r in rows]
    results = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=700))
    with open(out, "w", encoding="utf-8") as f:
        for r, x in zip(rows, results):
            f.write(json.dumps({**r, "text": x.outputs[0].text, "stopped": x.outputs[0].finish_reason == "stop"},
                               ensure_ascii=False) + "\n")
