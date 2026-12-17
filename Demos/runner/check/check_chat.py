"""Compare Qwen2 GGUF chat and reused KV against freshly rendered full prompts."""
import re
import subprocess

import gguf
from transformers import AutoTokenizer

from check_gguf import GG, HF
from check_runner import RUNNER, infer, require


def check(tokenizer, template, system, limit):
    question = "Give me one word for happy."
    follow = "And for sad?"
    cmd = [RUNNER, "--model", GG, "--greedy", "--chat", "--show-ids", "--max-tokens", str(limit)]
    history = []
    if system:
        cmd.extend(["--system", system])
        history.append({"role": "system", "content": system})
    run = subprocess.run(cmd, input=f"{question}\n{follow}\n/reset\n{question}\nquit\n",
                         capture_output=True, encoding="utf-8", check=True, timeout=90)
    ids = [list(map(int, line.split()[1:])) for line in run.stderr.splitlines() if line.startswith("ids ")]
    reuse = list(map(int, re.findall(r"reused=(\d+)", run.stderr)))
    counts = list(map(int, re.findall(r"prompt=(\d+)", run.stderr)))
    require(len(ids) == 3 and ids[0] == ids[2] and counts[0] == counts[2], run.stderr)
    require(reuse == [0, counts[0] + len(ids[0]) - 1, 0], reuse)
    outputs = []
    for i, prompt in enumerate([question, follow]):
        history.append({"role": "user", "content": prompt})
        rendered = tokenizer.apply_chat_template(history, chat_template=template, tokenize=False,
                                                  add_generation_prompt=True)
        text, actual, stop = infer(rendered, "--greedy", "--max-tokens", str(limit), model=GG)
        require(ids[i] == actual and counts[i] == int(stop[1]), (ids[i], actual, counts, stop))
        history.append({"role": "assistant", "content": text[:-1]})
        outputs.append(text)
    require(run.stdout == "".join(outputs + outputs[:1]), run.stdout)
    print(f"Chat PASS: system={system!r}, limit={limit}, prompt counts={counts}, reused={reuse}")


if __name__ == "__main__":
    template = gguf.GGUFReader(GG).fields["tokenizer.chat_template"].contents()
    tok = AutoTokenizer.from_pretrained(HF.resolve(), local_files_only=True)
    check(tok, template, "You are a helpful assistant.", 12)
    check(tok, template, None, 1)
