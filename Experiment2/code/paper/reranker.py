"""Optional local Qwen3 yes/no scoring of a short paper shortlist."""

from functools import lru_cache
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@lru_cache(maxsize=1)
def load(root):
    tok = AutoTokenizer.from_pretrained(
        root, local_files_only=True, padding_side="left"
    )
    model = AutoModelForCausalLM.from_pretrained(
        root, local_files_only=True, dtype=torch.float32
    ).eval()
    yes, no = tok.convert_tokens_to_ids(["yes", "no"])
    suffix = tok.encode(
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    )
    return tok, model, yes, no, suffix


@torch.inference_mode()
def scores(root, query, docs):
    tok, model, yes, no, suffix = load(root)
    prompts = []
    for d in docs:
        text = d["title"] + "\n" + "\n".join(d["texts"][:2])
        prompts.append(
            '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n<Instruct>: Retrieve scientific papers that answer the research question.\n<Query>: '
            + query
            + "\n<Document>: "
            + text
        )
    tokens = tok(
        prompts,
        truncation=True,
        max_length=256 - len(suffix),
        add_special_tokens=False,
    )
    batch = tok.pad(
        [dict(input_ids=t + suffix) for t in tokens.input_ids], return_tensors="pt"
    )
    logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, 0]
    return (logits[:, yes] - logits[:, no]).tolist()
