import argparse
import json
import os
import time
from pathlib import Path

from manifolds.config import load_config, read_json
from manifolds.text import hf_stream


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokens", type=float, default=3.3e8)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--docs_per_part", type=int, default=50000)
    args = parser.parse_args()
    src = load_config(args.config)["data"]
    if src["type"] != "hf":
        raise SystemExit(f"{args.config} reads local text already (data.type={src['type']})")
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.tmp"):
        f.unlink()
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(os.path.expanduser(args.tokenizer))

    def count(texts):
        if tok is None:
            return sum(len(t) for t in texts) // 4
        return sum(len(i) + 1 for i in tok(texts, add_special_tokens=False)["input_ids"])

    state_file = out / "progress.json"
    state = read_json(state_file) if state_file.exists() else dict(parts=0, docs=0, tokens=0)
    if state["tokens"] >= args.tokens:
        print(f"already have {state['tokens']:,} tokens in {out}")
        return
    print(
        f"resuming at part {state['parts']}, {state['docs']:,} docs, {state['tokens']:,} tokens"
        if state["docs"]
        else f"downloading {src['name']} ({src.get('config')}) -> {out}"
    )
    stream = hf_stream(dict(src), start=state["docs"])
    t0, docs = time.time(), []
    for text in stream:
        docs.append(text)
        if len(docs) < args.docs_per_part:
            continue
        state = write_part(out, state, docs, count)
        docs = []
        rate = state["tokens"] / max(time.time() - t0, 1)
        print(
            f"  part {state['parts']:4d} | {state['docs']:,} docs | {state['tokens'] / 1e6:,.0f}M tokens "
            f"| {rate / 1e6:.2f}M tok/s",
            flush=True,
        )
        if state["tokens"] >= args.tokens:
            break
    else:
        if docs:
            state = write_part(out, state, docs, count)
    print(f"done: {state['tokens']:,} tokens in {state['parts']} parts under {out}")


def write_part(out, state, docs, count):
    part = out / f"part_{state['parts']:05d}.jsonl"
    tmp = part.with_suffix(".jsonl.tmp")
    with open(tmp, "w") as f:
        for text in docs:
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    tmp.rename(part)
    state = dict(
        parts=state["parts"] + 1,
        docs=state["docs"] + len(docs),
        tokens=state["tokens"] + count(docs),
    )
    (out / "progress.json").write_text(json.dumps(state))
    return state


if __name__ == "__main__":
    main()
