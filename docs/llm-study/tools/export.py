"""인터랙티브 페이지용 데이터 뽑기 — llm-study 폴더에서: uv run python ../docs/llm-study/tools/export.py

만드는 것: data.js (모델 숫자 · BPE 합치기 표 · 학습 로그 · 코드 조각 · 검산용 정답)
"""

import ast
import base64
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from llm.char_tokenizer import chars, train_text  # noqa: E402
from llm.config import ModelConfig  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.tokenizer import encode, merges  # noqa: E402

OUT = Path(__file__).parent.parent / "data.js"

ckpt = torch.load("checkpoints/model.tying.s1.pt", map_location="cpu")
model = GPT(ModelConfig(**ckpt["config"]))
model.load_state_dict(ckpt["model"])
model.eval()

# 가중치: float16 으로 줄여 한 덩어리로 (lm_head.weight 는 wte 와 같은 것이라 뺀다)
index, parts, offset = {}, [], 0
for name, t in ckpt["model"].items():
    if name == "lm_head.weight":
        continue
    a = t.numpy().astype(np.float16).ravel()
    index[name] = [offset, a.size]
    offset += a.size
    parts.append(a)
weights = base64.b64encode(np.concatenate(parts).tobytes()).decode()

# 검산용: 파이썬이 낸 답을 같이 넣어, 브라우저(JS) 계산이 같은지 본다
prompt = "사용자: 배고파\n봇:"
ids = encode(prompt)
with torch.no_grad():
    last = model(torch.tensor([ids]))[0, -1]
top = torch.topk(last, 5)
check = {"prompt": prompt, "ids": ids, "top_ids": top.indices.tolist(), "top_logits": top.values.tolist()}


def source(path, name):
    """파일에서 함수 · 클래스 하나를 원문 그대로 (docstring · 주석 줄은 뺀다)"""
    text = Path(path).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            lines = text.splitlines()
            skip = set()
            for sub in ast.walk(node):
                body = getattr(sub, "body", None)
                if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                        and isinstance(getattr(body[0], "value", None), ast.Constant):
                    skip.update(range(body[0].lineno, body[0].end_lineno + 1))
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            kept = [lines[i - 1] for i in range(first, node.end_lineno + 1)
                    if i not in skip and lines[i - 1].strip() and not lines[i - 1].strip().startswith("#")]
            return "\n".join(kept)
    raise KeyError(f"{path}:{name}")


code = {
    key: source(path, name)
    for key, path, name in [
        ("config", "llm/config.py", "ModelConfig"),
        ("make", "data/make_dataset.py", "main"),
        ("dataset", "llm/dataset.py", "get_batch"),
        ("block", "llm/model.py", "Block"),
        ("attn", "llm/model.py", "CausalSelfAttention"),
        ("manual", "llm/model.py", "manual_attention"),
        ("gpt", "llm/model.py", "GPT"),
        ("rmsnorm", "llm/model.py", "RMSNorm"),
        ("rope", "llm/model.py", "apply_rope"),
        ("ffn", "llm/model.py", "FeedForward"),
        ("generate", "llm/generate.py", "generate"),
        ("reply", "llm/generate.py", "reply"),
        ("stats", "llm/bpe.py", "get_stats"),
        ("merge", "llm/bpe.py", "merge"),
        ("bpetrain", "llm/bpe.py", "train"),
    ]
}
code["trainloop"] = source("llm/train.py", "train")

logs = {}
for f in sorted(glob.glob("checkpoints/logs/*.json")):
    d = json.loads(Path(f).read_text(encoding="utf-8"))
    if d.get("seed") == 1 and d.get("label") in ("char", "bpe1024", "rmsnorm", "rope", "swiglu", "sdpa", "tying"):
        logs[d["label"]] = d["history"]

data = {
    "config": ckpt["config"],
    "index": index,
    "weights": weights,
    "merges": [list(p) for p in merges],
    "chars": "".join(chars),
    "sample": train_text[:600],
    "logs": logs,
    "code": code,
    "check": check,
}
OUT.write_text("window.DATA=" + json.dumps(data, ensure_ascii=False) + ";", encoding="utf-8")
print(OUT, round(OUT.stat().st_size / 2**20, 1), "MB", list(logs), check["ids"])
print(code["trainloop"])
