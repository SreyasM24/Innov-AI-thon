"""python -m unittest discover tests   (no GPU needed; tests that need torch are skipped without it)"""
import sys
import tempfile
import time
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1]))


@unittest.skipUnless(find_spec("torch") and find_spec("transformers") and find_spec("peft"), "needs torch and peft")
class SolveVote(unittest.TestCase):
    def test_refilled_batch_equals_one_by_one(self):
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
        import solve_vote as v
        words = {f"w{i}": i for i in range(64)} | {"<pad>": 64, "<unk>": 65}
        raw = Tokenizer(models.WordLevel(words, unk_token="<unk>"))
        raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>", padding_side="left")
        torch.manual_seed(0)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=66, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                             num_attention_heads=2, num_key_value_heads=2, head_dim=16)).eval()
        model.generation_config.eos_token_id = [3, 64]
        rows = [{"id": str(i), "question": " ".join(f"w{(i * 7 + j * j) % 64}" for j in range(3 + i % 9))} for i in range(40)]
        with patch.multiple(v, BATCH=5, MAX_NEW_TOKENS=64, THINK_TOKENS=48, build_prompt=lambda tok, q: q):
            texts, tokens = {}, {}
            v.run_shard("H1", "cpu", tok, model, rows, False, float("inf"), texts, tokens)
            for r in rows:
                want = v.continue_batch(tok, model, [tok(r["question"])["input_ids"]], 64)[0]
                self.assertEqual((texts[r["id"]], tokens[r["id"]]), (tok.decode(want, skip_special_tokens=True), len(want)))
            self.assertGreater(len(set(tokens.values())), 3)  # sequences really end at different times
            texts, tokens = {}, {}
            v.run_shard("base", "cpu", tok, model, rows, True, float("inf"), texts, tokens)
            self.assertEqual(len(texts), len(rows))
            self.assertLessEqual(max(tokens.values()), 64)
            texts = {}
            v.run_shard("H1", "cpu", tok, model, rows, False, 0, texts, {})
            self.assertEqual(texts, {})


@unittest.skipUnless(find_spec("torch") and find_spec("peft"), "needs torch and peft")
class SolveVllm(unittest.TestCase):
    """The voting steps with a stand-in for the vLLM engine, so no GPU is needed."""

    def run_vote(self, script, t0):
        import solve as v
        from types import ModuleType, SimpleNamespace as N

        class Tok:  # one token per character
            all_special_ids = [0]
            def decode(self, ids, skip_special_tokens=True): return "".join(map(chr, ids)).replace("\0", "")
            def __call__(self, text, add_special_tokens=False): return {"input_ids": [ord(c) for c in text]}

        class Engine:
            def __init__(self): self.queue, self.asked = [], []
            def add_request(self, rid, prompt, params, lora_request=None): self.queue.append((rid, prompt["prompt_token_ids"], params, lora_request))
            def has_unfinished_requests(self): return bool(self.queue)
            def abort_request(self, rids): self.queue = [q for q in self.queue if q[0] not in rids]
            def step(self):
                rid, prompt, params, lora = self.queue.pop()  # finishes out of order, as vLLM does
                text = "".join(map(chr, prompt))
                self.asked.append((lora, text, params.max_tokens))
                out = [ord(c) for c in script[lora or "base", text]]
                return [N(request_id=rid, finished=True, outputs=[N(token_ids=out)])]

        vllm, sampling = ModuleType("vllm"), ModuleType("vllm.sampling_params")
        vllm.SamplingParams = sampling.RepetitionDetectionParams = lambda **k: N(**k)
        sampling.RequestOutputKind = N(FINAL_ONLY=2)
        engine, tok = Engine(), Tok()
        prompts = {i: [ord(i)] for i in "ab"}
        with patch.dict(sys.modules, {"vllm": vllm, "vllm.sampling_params": sampling}), patch("builtins.print"):
            tokens, self.answers, _ = v.run_vote(engine, tok, prompts, {"H1": "H1", "H2": "H2"}, t0)
        return engine, {s: {i: tok.decode(x) for i, x in d.items()} for s, d in tokens.items()}

    def test_qwen_votes_on_disagreements_until_one_answer_leads(self):
        script = {("H1", "a"): "ANSWER: 7\0", ("H2", "a"): "ANSWER: 7.0", ("H1", "b"): "ANSWER: 1", ("H2", "b"): "ANSWER: 2",
                  ("base", "b"): "hmm\0", ("base", "bhmm\n\nANSWER:"): " 2"}
        engine, texts = self.run_vote(script, time.time())
        self.assertEqual(texts["Qwen 1"], {"b": "hmm\n\nANSWER: 2"})
        self.assertEqual([k for k in texts if "Qwen" in k], ["Qwen 1", "Qwen 2"])  # 2 votes to 1, then 3 to 1
        self.assertEqual(self.answers, {"a": "7", "b": "2"})
        self.assertEqual([x[2] for x in engine.asked if x[0] is None], [1000, 1024 - 1000 - len("\n\nANSWER:")] * 2)

    def test_leader(self):
        import solve as v
        for answers, want in ((["", ""], ("", 0)), (["5", "6"], ("5", 0)), (["5", "6", "4"], ("4", 0)), (["", "6", "6.0", "4"], ("6.0", 1)),
                              (["1", "2", "3", "", "3 km", "3"], ("3", 2)), (["5", "", ""], ("5", 1))):
            self.assertEqual(v.leader(answers), want, answers)

    def test_tied_embedding_is_counted_once(self):
        import torch
        import solve as v
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as d:
            for name in ("base", "adapter_h1"):
                (Path(d) / name).mkdir()
            save_file({"model.embed_tokens.weight": torch.zeros(5, 4), "lm_head.weight": torch.zeros(5, 4)}, f"{d}/base/model.safetensors")
            save_file({"lora_A": torch.zeros(2, 3)}, f"{d}/adapter_h1/adapter_model.safetensors")
            for tied, want in ((True, 26), (False, 46)):
                (Path(d) / "base" / "config.json").write_text('{"tie_word_embeddings": %s}' % str(tied).lower())
                self.assertEqual(v.count_parameters(d), want)

    def test_time_limit_drops_answers_without_failing(self):
        engine, texts = self.run_vote({}, 0)
        self.assertEqual((engine.asked, texts), ([], {"H1": {}, "H2": {}, "Qwen 1": {}}))

    def supervise(self, steps, then, **limits):
        """A stand-in for the vLLM process: saves `steps` steps, then runs the code `then`."""
        import solve as v
        code = ("import json, sys, time; "
                f"n = {steps}; n < 0 or json.dump({{'seconds': dict.fromkeys(range(n))}}, open(sys.argv[1] + '/run_info.json', 'w')); {then}")
        with tempfile.TemporaryDirectory() as d, patch.multiple(v, **(limits or {"LOAD_MINUTE": 1})), patch("builtins.print"):
            return v.supervise([sys.executable, "-c", code, d], d, time.time())

    def test_failed_or_hanging_vllm_is_noticed(self):
        self.assertEqual(self.supervise(3, "sys.exit(0)"), 3)
        self.assertEqual(self.supervise(-1, "sys.exit(1)"), -1)
        self.assertEqual(self.supervise(2, "sys.exit(1)"), 2)  # the saved rounds are kept
        for steps, limit in ((-1, "LOAD_MINUTE"), (0, "ADAPTER_MINUTE"), (2, "END_MINUTE")):
            start = time.time()
            self.assertEqual(self.supervise(steps, "time.sleep(60)", **{limit: 0.02}), steps)
            self.assertLess(time.time() - start, 30)

    def test_files_of_an_older_run_do_not_count(self):
        import os
        import solve as v
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "run_info.json").write_text('{"seconds": {"a": 1, "b": 1}}')
            os.utime(f"{d}/run_info.json", (1, 1))
            self.assertEqual(v.steps_saved(d, time.time()), -1)


if __name__ == "__main__":
    unittest.main()
