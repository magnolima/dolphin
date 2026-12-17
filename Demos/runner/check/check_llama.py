"""R5 Llama on SmolLM2-135M: the original tokenizer (no BOS) and the local BOS fixture.

Build the runner, qwen_probe and model_probe, and run make_llama_reference.py first.
"""

import json
import shutil
import tempfile
from pathlib import Path

from check_qwen import check
from check_runner import run

MODELS = Path("output/models")


def malformed_tokenizers(work):
    # Fail while reading the tokenizer, before any weight file is needed.
    source = MODELS / "smollm2-135m-bos"
    shutil.copyfile(source / "config.json", work / "config.json")
    spec = json.loads((source / "tokenizer.json").read_text(encoding="utf-8"))

    def reject(obj, key, value, error):
        saved = obj[key]
        obj[key] = value
        (work / "tokenizer.json").write_text(json.dumps(spec), encoding="utf-8")
        run("infer", "--prompt", "test", model=work, error=error)
        obj[key] = saved

    model = spec["model"]
    vocab = model["vocab"]
    reject(vocab, "a", vocab["b"], "byte ID")
    reject(vocab, "a", len(vocab), "non-contiguous vocabulary IDs")
    reject(model, "unk_token", "<|endoftext|>", "unknown-token replacement")
    template = spec["post_processor"]["processors"][-1]
    reject(template["special_tokens"]["<|endoftext|>"], "ids", [len(vocab)], "template token ID")
    reject(template, "single", template["single"][::-1], "template piece before sequence A")
    print("Llama validation PASS: duplicate and sparse IDs, unknown token, invalid BOS and suffix rejected")


def native_formats(work):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from check_model import compare

    torch.manual_seed(1234)
    cfg = LlamaConfig(vocab_size=97, hidden_size=48, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, num_hidden_layers=2,
                      intermediate_size=81, max_position_embeddings=133,
                      attention_bias=True, mlp_bias=True, tie_word_embeddings=False)
    cfg._attn_implementation = "eager"
    ids = list(range(17))
    probe = work / "probe.json"
    probe.write_text(json.dumps({"sequences": [{"input_ids": ids}]}))
    for dtype in (torch.float16, torch.bfloat16):
        model = LlamaForCausalLM(cfg).eval()
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name.endswith(".bias"):
                    param.normal_(std=0.04)
            model.to(dtype).save_pretrained(work / "native")
            model.float().save_pretrained(work / "expanded")
            ref = model(torch.tensor([ids])).logits[0].numpy()
        worst = compare(work / "native", probe, work, [ref])
        native = (work / "logits.f32").read_bytes()
        compare(work / "expanded", probe, work, [ref])
        if native != (work / "logits.f32").read_bytes():
            raise AssertionError(f"{dtype} differs from expanded FP32")
        # One differently typed projection in each group forces separate launches.
        from safetensors.torch import load_file, save_file
        path = work / "native" / "model.safetensors"
        mixed = {key: value.clone() for key, value in load_file(path).items()}
        for key in mixed:
            if key.endswith(("k_proj.weight", "up_proj.weight")):
                mixed[key] = mixed[key].float()
        save_file(mixed, path)
        compare(work / "native", probe, work, [ref])
        if native != (work / "logits.f32").read_bytes():
            raise AssertionError(f"{dtype} mixed projection fallback differs from fusion")
        print(f"Llama {dtype} PASS, max diff {worst:.9g}, expanded FP32 and mixed identical")


def main():
    check(MODELS / "smollm2-135m", "Llama (no BOS)")
    check(MODELS / "smollm2-135m-bos", "Llama (BOS fixture)")
    with tempfile.TemporaryDirectory(dir=MODELS.parent) as folder:
        malformed_tokenizers(Path(folder))
        native_formats(Path(folder))


if __name__ == "__main__":
    main()
