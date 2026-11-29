import argparse
import random

from manifolds.concepts import ACTS, CONCEPTS, NAMES, PLACES, fill
from manifolds.config import ROOT
from manifolds.tasks import TASKS


def corpus(n_docs=3000, seed=0):
    rng = random.Random(seed)
    docs = []
    for _ in range(n_docs):
        sentences = []
        for _ in range(rng.randint(3, 8)):
            concept = rng.choice(list(CONCEPTS))
            spec = CONCEPTS[concept]
            values = spec["values"]
            if concept == "plural":
                value = rng.choice(["cat", "dogs", "trees"])
            else:
                value = rng.choice(values)
            sentences.append(fill(rng.choice(spec["templates"]), value, rng)[0])
            if concept in TASKS:
                task = rng.choice(TASKS[concept]["train"] + TASKS[concept]["test"])
                vi = rng.randrange(len(values))
                answer = values[(vi + 1) % len(values)]
                sentences.append(task.replace("{X}", values[vi]) + " " + answer + ".")
        docs.append(" ".join(sentences))
    return docs


def main():
    argparse.ArgumentParser().parse_args()
    from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers, decoders
    from transformers import Gemma2Config, Gemma2ForCausalLM, PreTrainedTokenizerFast

    out = ROOT / "smoke" / "tiny_gemma2"
    out.mkdir(parents=True, exist_ok=True)
    docs = corpus()
    text_dir = ROOT / "smoke" / "local_text"
    text_dir.mkdir(parents=True, exist_ok=True)
    (text_dir / "corpus.txt").write_text("\n\n".join(docs))

    bpe = Tokenizer(models.BPE(unk_token="<unk>"))
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=2000,
        special_tokens=["<pad>", "<eos>", "<bos>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    bpe.train_from_iterator(docs + [" ".join(NAMES + PLACES + ACTS)], trainer)
    bos = bpe.token_to_id("<bos>")
    bpe.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", bos)]
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=bpe,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    tok.save_pretrained(out)

    cfg = Gemma2Config(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        sliding_window=64,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    Gemma2ForCausalLM(cfg).save_pretrained(out)
    print(f"tiny model -> {out}  (vocab {len(tok)})\ncorpus -> {text_dir}")


if __name__ == "__main__":
    main()
