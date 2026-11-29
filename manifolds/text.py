import json
import os
import queue
import time
from pathlib import Path

from .config import ROOT

END_OF_STREAM = object()


def put_until_stopped(out_queue, item, stop):
    while not stop.is_set():
        try:
            out_queue.put(item, timeout=1)
            return True
        except queue.Full:
            pass
    return False


def hf_stream(src, start=0):
    from datasets import load_dataset

    field, n, waited = src.get("text_field", "text"), start, 0
    limit = 60 * float(os.environ.get("STREAM_RETRY_MIN", 60))
    while True:
        try:
            ds = load_dataset(
                src["name"], name=src.get("config"), split=src.get("split", "train"), streaming=True
            )
            if n:
                ds = ds.skip(n)
            for example in ds:
                yield example[field]
                n += 1
                waited = 0
            return
        except Exception as e:
            if waited >= limit:
                raise RuntimeError(
                    f"cannot stream {src['name']} from Hugging Face ({type(e).__name__}: {e}); "
                    f"download it with run.download_text and set TEXT_DIR"
                ) from e
            print(
                f"[text] stream error after {n} docs ({type(e).__name__}: {str(e)[:120]}); "
                f"retrying in 60 s ({waited // 60:.0f}/{limit // 60:.0f} min)",
                flush=True,
            )
            time.sleep(60)
            waited += 60


def local_documents(src):
    path = Path(os.path.expanduser(src["path"]))
    path = path if path.is_absolute() else ROOT / path
    files = sorted(path.rglob("*.txt")) + sorted(path.rglob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no .txt/.jsonl files under {path}")
    for f in files:
        if f.suffix == ".jsonl":
            with open(f) as lines:
                for line in lines:
                    yield json.loads(line)[src.get("text_field", "text")]
        else:
            yield from f.read_text(errors="ignore").split("\n\n")


def text_stream(cfg, split="train"):
    src = cfg["data"]
    holdout_mod = src.get("holdout_mod", 50)
    docs = hf_stream(src) if src["type"] == "hf" else local_documents(src)
    for i, text in enumerate(docs):
        is_eval = i % holdout_mod == 0
        if (split == "eval") == is_eval and text and text.strip():
            yield text


def token_chunks(tok, texts, ctx_len):
    buf = []
    for text in texts:
        buf.extend(tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id])
        while len(buf) >= ctx_len - 1:
            yield [tok.bos_token_id] + buf[: ctx_len - 1]
            buf = buf[ctx_len - 1 :]
