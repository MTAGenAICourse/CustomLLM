"""
Lab 38 - Fine-tune a small LLM with LoRA on your laptop's CPU (PyTorch + PEFT).

RAG (Labs 31-36) gives a model the company's knowledge. Fine-tuning gives it the company's behaviour.
Here a 0.6-billion-parameter model learns Zefira ticket triage from the Lab 37 dataset: ticket in,
one strict JSON record out. The runbook rules are NOT in the prompt - after training they are in the weights.

    1. load the base model (Qwen3-0.6B) and measure it on the test tickets            -> "before"
    2. freeze it and attach LoRA adapters: two small matrices A and B beside each attention projection
    3. train only A and B on the train tickets; the loss is computed on the answer tokens only
    4. measure again                                                                  -> "after"
    5. save the adapter (a few MB) - Lab 39 loads it into OpenVINO

Setup (once):  pip install -r requirements.txt                (torch, transformers, peft)
The base model (about 1.4 GB) is downloaded from Hugging Face to your HF cache on first run.
Run from the repo root:
    python Custom_lab38_finetune_lora.py --quick      # 1 epoch, about 10 minutes: the JSON format is learned
    python Custom_lab38_finetune_lora.py              # 3 epochs, about 25 minutes: the run measured in the slides

Qwen3 is a "thinking" model. We switch thinking off in the chat template (enable_thinking=False),
both when training and when testing, so that the model answers with the JSON record directly.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
DATA = HERE / "finetune_data"
BASE_MODEL = "Qwen/Qwen3-0.6B"

# The whole prompt. No rules, no allowed values: the tuned model has to know them.
SYSTEM = ("You are Zefira's support triage assistant. Reply with one JSON object with the keys "
          "product, severity, team, summary and nothing else.")
FIELDS = ["product", "severity", "team"]


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def build_prompt(tokenizer, ticket):
    """System + ticket in the model's own chat format, ending where the assistant starts to answer."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ticket}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def target_text(record):
    """What the model must write: the record as one line of JSON, keys always in the same order."""
    return json.dumps({k: record[k] for k in FIELDS + ["summary"]}, ensure_ascii=False)


def parse_record(text):
    """Return the first JSON object in the model's output, or None when there is no valid one."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        record = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return record if isinstance(record, dict) else None


def score(outputs, records):
    """Share of valid JSON, exact match per field, and all three fields correct."""
    n = len(records)
    parsed = [parse_record(o) for o in outputs]
    result = {"valid_json": sum(p is not None for p in parsed) / n}
    for field in FIELDS:
        result[field] = sum(p is not None and p.get(field) == r[field] for p, r in zip(parsed, records)) / n
    result["all_three"] = sum(p is not None and all(p.get(f) == r[f] for f in FIELDS) for p, r in zip(parsed, records)) / n
    return result


@torch.no_grad()
def generate(model, tokenizer, tickets, batch_size=8, max_new_tokens=80):
    """Greedy decoding, several tickets at a time (padding on the left so every prompt ends at the same place)."""
    model.eval()
    outputs = []
    for i in range(0, len(tickets), batch_size):
        prompts = [build_prompt(tokenizer, t) for t in tickets[i:i + batch_size]]
        enc = tokenizer(prompts, return_tensors="pt", padding=True)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        outputs += tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outputs


def evaluate(model, tokenizer, records, label):
    start = time.time()
    outputs = generate(model, tokenizer, [r["ticket"] for r in records])
    result = score(outputs, records)
    print(f"  {label:14s} valid JSON {result['valid_json']:4.0%} | product {result['product']:4.0%} | "
          f"severity {result['severity']:4.0%} | team {result['team']:4.0%} | all three {result['all_three']:4.0%}"
          f"   ({time.time() - start:.0f} s for {len(records)} tickets)")
    return result, outputs


def make_batch(tokenizer, records):
    """Tokenize prompt + answer. Labels are -100 (ignored by the loss) everywhere except on the answer."""
    rows = []
    for r in records:
        prompt_ids = tokenizer(build_prompt(tokenizer, r["ticket"]))["input_ids"]
        answer_ids = tokenizer(target_text(r) + tokenizer.eos_token)["input_ids"]
        rows.append((prompt_ids + answer_ids, [-100] * len(prompt_ids) + answer_ids))
    width = max(len(ids) for ids, _ in rows)
    input_ids = torch.full((len(rows), width), tokenizer.pad_token_id)
    labels = torch.full((len(rows), width), -100)
    attention = torch.zeros((len(rows), width), dtype=torch.long)
    for i, (ids, lab) in enumerate(rows):        # pad on the right while training
        input_ids[i, :len(ids)] = torch.tensor(ids)
        labels[i, :len(lab)] = torch.tensor(lab)
        attention[i, :len(ids)] = 1
    return input_ids, attention, labels


def main():
    parser = argparse.ArgumentParser(description="Lab 38: LoRA fine-tuning of a small LLM on CPU")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank r: size of the two small matrices")
    parser.add_argument("--eval-n", type=int, default=30, help="test tickets to measure before/after (0 = all; Lab 39 measures all)")
    parser.add_argument("--quick", action="store_true", help="1 epoch, measure on 16 tickets")
    parser.add_argument("--out-dir", default=str(HERE / "finetune_out" / "triage_lora"))
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = PyTorch default)")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)

    train, test = load_jsonl(DATA / "tickets_train.jsonl"), load_jsonl(DATA / "tickets_test.jsonl")
    if args.quick:
        args.epochs, args.eval_n = 1, 16
    if args.eval_n:
        test = test[:args.eval_n]

    # 1. Base model, measured before any training
    print(f"Loading {BASE_MODEL} (PyTorch, CPU, {torch.get_num_threads()} threads)...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.padding_side = "left"              # for batched generation
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    print(f"Train tickets: {len(train)}   test tickets: {len(test)}\n\nBefore training:")
    before, _ = evaluate(model, tokenizer, test, "base model")

    # 2. Freeze the model and add LoRA adapters to the attention projections.
    #    Each adapted layer computes  W x + (alpha / r) * B A x  ; W stays frozen, only A and B train.
    #    alpha = r makes the factor 1, so the adapter applies at weight 1.0 in every runtime (Lab 39).
    lora = LoraConfig(r=args.rank, lora_alpha=args.rank, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\nLoRA rank {args.rank}: training {trainable:,} of {total:,} parameters ({trainable / total:.2%})")

    # 3. A plain training loop: forward, loss on the answer tokens, backward, step
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    # Tickets of similar length share a batch, so little of each step is spent on padding.
    train.sort(key=lambda r: len(r["ticket"]))
    batches = [train[i:i + args.batch_size] for i in range(0, len(train), args.batch_size)]
    print(f"Training: {args.epochs} epoch(s) x {len(batches)} steps, batch {args.batch_size}, lr {args.lr}")
    start, step, recent = time.time(), 0, []
    for epoch in range(args.epochs):
        random.shuffle(batches)
        model.train()
        for batch in batches:
            input_ids, attention, labels = make_batch(tokenizer, batch)
            loss = model(input_ids=input_ids, attention_mask=attention, labels=labels).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            recent.append(loss.item())
            if step == 1 or step % 10 == 0 or step == args.epochs * len(batches):
                print(f"  epoch {epoch + 1}  step {step:3d}  loss {sum(recent) / len(recent):.3f}   {time.time() - start:5.0f} s")
                recent = []
    train_seconds = time.time() - start

    # 4. Measure again, with exactly the same prompt
    print("\nAfter training:")
    after, outputs = evaluate(model, tokenizer, test, "base + LoRA")
    print(f"\n  ticket : {test[0]['ticket'][:150]}")
    print(f"  model  : {outputs[0]}")
    print(f"  truth  : {target_text(test[0])}")

    # 5. Save only the adapter
    out_dir = Path(args.out_dir)
    model.save_pretrained(out_dir, save_embedding_layers=False)      # A and B only; the vocabulary did not change
    adapter_mb = (out_dir / "adapter_model.safetensors").stat().st_size / 1e6
    print(f"\nTraining took {train_seconds / 60:.1f} min for {step} steps.")
    print(f"Adapter saved to {out_dir}  ({adapter_mb:.1f} MB for {trainable:,} parameters; "
          f"the frozen base model has {total - trainable:,})")
    print(f"All three fields correct: {before['all_three']:.0%} -> {after['all_three']:.0%}")
    print("Next: python Custom_lab39_finetune_openvino.py")


if __name__ == "__main__":
    main()
