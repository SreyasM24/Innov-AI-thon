"""The one shared prompt, copied exactly from the official solve.py. Use it for training and inference."""

SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")


def build_messages(question):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]


def build_prompt(tok, question, thinking=False):
    msgs = build_messages(question)
    try:  # Qwen3: non-thinking mode by default, as in solve.py
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
