"""Fine-tune a small open LLM with LoRA and compare it with the original.

Needs a GPU, for example a free Google Colab session. See docs/finetuning.md.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

FAULTS = ["normal", "congestion", "interference", "hardware_failure"]


def fingerprint(path):
    """Identifies the examples, so that scores from two computers can be compared safely."""
    examples = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    names = "".join(sorted(e["tower_id"] + e["time"] for e in examples))
    return hashlib.md5(names.encode()).hexdigest()


def read(path):
    return [json.loads(line)["messages"] for line in Path(path).read_text().splitlines()]


def encode(tokenizer, messages):
    """Only the answer counts for the loss. The question is masked with -100."""
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False,
                                           add_generation_prompt=True)
    question = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    reply = tokenizer(messages[-1]["content"] + tokenizer.eos_token,
                      add_special_tokens=False)["input_ids"]
    return {"input_ids": question + reply, "labels": [-100] * len(question) + reply}


def make_collator(pad_id):
    def collate(rows):
        size = max(len(r["input_ids"]) for r in rows)

        def pad(key, value):
            return torch.tensor([r[key] + [value] * (size - len(r[key])) for r in rows])

        mask = [[1] * len(r["input_ids"]) + [0] * (size - len(r["input_ids"])) for r in rows]
        return {"input_ids": pad("input_ids", pad_id), "labels": pad("labels", -100),
                "attention_mask": torch.tensor(mask)}
    return collate


@torch.no_grad()
def evaluate(model, tokenizer, examples, batch_size=16):
    """Share of correct fault names, and macro F1 over the four classes."""
    model.eval()
    tokenizer.padding_side = "left"
    pairs = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        prompts = [tokenizer.apply_chat_template(m[:-1], tokenize=False,
                                                 add_generation_prompt=True) for m in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False,
                           return_token_type_ids=False).to(model.device)
        output = model.generate(**inputs, max_new_tokens=16, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:],
                                       skip_special_tokens=True)
        for messages, text in zip(batch, texts):
            truth = re.search(r"Fault: (\w+)", messages[-1]["content"]).group(1)
            found = re.search("|".join(FAULTS), text.lower().replace(" ", "_"))
            pairs.append((truth, found.group() if found else "none"))
    f1 = []
    for fault in FAULTS:
        hits = sum(t == p == fault for t, p in pairs)
        f1.append(2 * hits / max(1, sum(t == fault for t, _ in pairs)
                                 + sum(p == fault for _, p in pairs)))
    return {"accuracy": sum(t == p for t, p in pairs) / len(pairs), "macro_f1": sum(f1) / 4}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--data", default="data/finetune")
    parser.add_argument("--output", default="models/finetuned")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--limit", type=int, help="use only this many examples, for a quick test")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    gpu = torch.cuda.is_available()
    # Free Colab GPUs (T4) have no real support for bf16, so they use fp16.
    half = gpu and not torch.cuda.is_bf16_supported(including_emulation=False)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32)
    if gpu:
        model = model.to("cuda")

    train, validation, test = (read(f"{args.data}/{n}.jsonl")[:args.limit]
                               for n in ("train", "validation", "test"))
    before = evaluate(model, tokenizer, test)
    print("Before:", before)

    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=f"{args.output}/checkpoints", num_train_epochs=args.epochs,
            per_device_train_batch_size=8, learning_rate=2e-4, logging_steps=20,
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
            load_best_model_at_end=True, metric_for_best_model="eval_loss",
            greater_is_better=False, remove_unused_columns=False, report_to="none",
            fp16=half, bf16=gpu and not half, seed=42),
        train_dataset=[encode(tokenizer, m) for m in train],
        eval_dataset=[encode(tokenizer, m) for m in validation],
        data_collator=make_collator(tokenizer.pad_token_id))
    trainer.train()

    after = evaluate(trainer.model, tokenizer, test)
    print("After: ", after)
    merged = trainer.model.merge_and_unload().to(torch.float16)  # half the size on disk
    merged.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    Path(args.output, "results.json").write_text(json.dumps(
        {"base": args.base, "test_examples": len(test),
         "test_fingerprint": fingerprint(f"{args.data}/test.jsonl"),
         "before": before, "after": after},
        indent=2))
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
