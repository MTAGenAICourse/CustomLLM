"""
Lab 39 - Run the fine-tuned model with OpenVINO GenAI and measure what fine-tuning bought.

The LoRA adapter from Lab 38 is a small file of extra matrices. OpenVINO GenAI loads it next to the
unchanged base model and can switch it on and off per request - no merge, no second copy of the model.

Three systems answer the same held-out tickets:
    (a) base model,  short prompt                         adapter OFF
    (b) base model,  the whole support runbook in prompt  adapter OFF   <- "put the rules in the context"
    (c) tuned model, the same short prompt as (a)         adapter ON    <- "put the rules in the weights"

Measured per system: valid JSON, exact match on product / severity / team, all three correct,
prompt tokens and seconds per ticket. The table is printed and written to output/.

Setup (once), from the repo root:
    hf download OpenVINO/Qwen3-0.6B-fp16-ov --local-dir Qwen3-0.6B-fp16-ov
    python Custom_lab38_finetune_lora.py          # creates finetune_out/triage_lora
Run from the repo root:
    python Custom_lab39_finetune_openvino.py
    python Custom_lab39_finetune_openvino.py --limit 20 --device GPU
"""
import argparse
import json
import time
from pathlib import Path

import openvino_genai as ov_genai

HERE = Path(__file__).parent
REPO = HERE  # this folder holds the model, the adapter and output/

# Must be the prompt the adapter was trained with (Lab 38).
SYSTEM = ("You are Zefira's support triage assistant. Reply with one JSON object with the keys "
          "product, severity, team, summary and nothing else.")
FIELDS = ["product", "severity", "team"]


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


def run_system(pipe, tokenizer, tickets, system_prompt, adapters, max_new_tokens):
    """Answer every ticket with one configuration; return outputs, mean prompt tokens, seconds per ticket."""
    outputs, prompt_tokens, start = [], 0, time.time()
    for ticket in tickets:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": ticket}]
        # Qwen3 is a thinking model: enable_thinking=False makes it answer directly, as in training.
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                               extra_context={"enable_thinking": False})
        prompt_tokens += tokenizer.encode(prompt).input_ids.shape[1]
        outputs.append(pipe.generate(prompt, max_new_tokens=max_new_tokens, do_sample=False,
                                     apply_chat_template=False,      # the prompt is already formatted
                                     adapters=adapters))             # which LoRA adapters are active for this call
    return outputs, prompt_tokens / len(tickets), (time.time() - start) / len(tickets)


def score(outputs, records):
    n = len(records)
    parsed = [parse_record(o) for o in outputs]
    result = {"valid_json": sum(p is not None for p in parsed) / n}
    for field in FIELDS:
        result[field] = sum(p is not None and p.get(field) == r[field] for p, r in zip(parsed, records)) / n
    correct = [p is not None and all(p.get(f) == r[f] for f in FIELDS) for p, r in zip(parsed, records)]
    result["all_three"] = sum(correct) / n
    return result, correct


def main():
    parser = argparse.ArgumentParser(description="Lab 39: base vs rules-in-prompt vs LoRA-tuned, on OpenVINO")
    parser.add_argument("--model-dir", default=str(REPO / "Qwen3-0.6B-fp16-ov"))
    parser.add_argument("--adapter", default=str(HERE / "finetune_out" / "triage_lora" / "adapter_model.safetensors"))
    parser.add_argument("--device", default="CPU", choices=["CPU", "GPU"])
    parser.add_argument("--limit", type=int, default=0, help="use only the first N test tickets (0 = all)")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    args = parser.parse_args()

    records = [json.loads(line) for line in open(HERE / "finetune_data" / "tickets_test.jsonl", encoding="utf-8")]
    if args.limit:
        records = records[:args.limit]
    tickets = [r["ticket"] for r in records]
    runbook = (HERE / "documents" / "support_runbook.md").read_text(encoding="utf-8")

    # 1. One base model, one adapter registered with it. The adapter file is tiny next to the model.
    adapter = ov_genai.Adapter(args.adapter)
    adapter_on = ov_genai.AdapterConfig(adapter)       # weight 1.0 (Lab 38 trained with alpha = r)
    adapter_off = ov_genai.AdapterConfig()             # no adapters: the plain base model
    print(f"Loading {Path(args.model_dir).name} on {args.device} with adapter {Path(args.adapter).parent.name} "
          f"({Path(args.adapter).stat().st_size / 1e6:.1f} MB)...")
    pipe = ov_genai.LLMPipeline(args.model_dir, args.device, adapters=adapter_on)
    tokenizer = pipe.get_tokenizer()

    # 2. Same pipeline object, adapter switched per call
    print(f"\nOne ticket, adapter off then on:\n  ticket     : {tickets[0][:160]}")
    for name, adapters in (("adapter OFF", adapter_off), ("adapter ON ", adapter_on)):
        out, _, seconds = run_system(pipe, tokenizer, tickets[:1], SYSTEM, adapters, args.max_new_tokens)
        print(f"  {name}: {' '.join(out[0].split())[:200]}   ({seconds:.1f} s)")
    print(f"  truth      : {json.dumps({k: records[0][k] for k in FIELDS})}")

    # 3. The three systems on the whole test set
    systems = [
        ("(a) base, short prompt", SYSTEM, adapter_off),
        ("(b) base, runbook in prompt", SYSTEM + "\n\nFollow this runbook exactly.\n\n" + runbook, adapter_off),
        ("(c) LoRA-tuned, short prompt", SYSTEM, adapter_on),
    ]
    print(f"\nMeasuring {len(records)} test tickets x {len(systems)} systems...")
    rows, correct_by_system, outputs_by_system = [], {}, {}
    for name, system_prompt, adapters in systems:
        outputs, prompt_tokens, seconds = run_system(pipe, tokenizer, tickets, system_prompt, adapters, args.max_new_tokens)
        result, correct = score(outputs, records)
        rows.append({"system": name, **result, "prompt_tokens": round(prompt_tokens), "seconds_per_ticket": round(seconds, 2)})
        correct_by_system[name], outputs_by_system[name] = correct, outputs
        print(f"  done: {name}")

    # 4. The table
    header = f"{'system':30s} {'valid JSON':>10s} {'product':>8s} {'severity':>9s} {'team':>6s} {'all three':>10s} {'prompt tok':>11s} {'s/ticket':>9s}"
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(f"{r['system']:30s} {r['valid_json']:10.0%} {r['product']:8.0%} {r['severity']:9.0%} {r['team']:6.0%} "
                     f"{r['all_three']:10.0%} {r['prompt_tokens']:11d} {r['seconds_per_ticket']:9.2f}")
    print("\n" + "\n".join(lines))

    # 5. Where do they differ? All three fields correct, by the kind of ticket (the "case" from Lab 37)
    cases = sorted({r["case"] for r in records})
    case_lines = [f"{'kind of ticket':20s} {'n':>3s}  " + "  ".join(f"{name[:3]:>5s}" for name, _, _ in systems)]
    for case in cases:
        idx = [i for i, r in enumerate(records) if r["case"] == case]
        shares = [sum(correct_by_system[name][i] for i in idx) / len(idx) for name, _, _ in systems]
        case_lines.append(f"{case:20s} {len(idx):3d}  " + "  ".join(f"{s:5.0%}" for s in shares))
    print("\nAll three fields correct, by kind of ticket:\n" + "\n".join(case_lines))

    # 6. Read the mistakes: the first few tickets the tuned model got wrong
    tuned = systems[-1][0]
    wrong = [i for i, ok in enumerate(correct_by_system[tuned]) if not ok]
    print(f"\nThe tuned model is wrong on {len(wrong)} of {len(records)} tickets. The first {min(4, len(wrong))}:")
    for i in wrong[:4]:
        guess = parse_record(outputs_by_system[tuned][i]) or {}
        print(f"  ticket: {tickets[i][:140]}")
        print(f"    truth {[records[i][f] for f in FIELDS]}   model {[guess.get(f) for f in FIELDS]}")

    out_dir = REPO / "output"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "lab39_finetune_outputs.jsonl", "w", encoding="utf-8") as f:     # every answer, for a closer look
        for i, r in enumerate(records):
            f.write(json.dumps({"case": r["case"], "ticket": r["ticket"], "truth": {k: r[k] for k in FIELDS},
                                **{name[:3]: outputs_by_system[name][i] for name, _, _ in systems}}, ensure_ascii=False) + "\n")
    (out_dir / "lab39_finetune_comparison.txt").write_text(
        f"Lab 39 - {Path(args.model_dir).name} on {args.device}, {len(records)} test tickets\n\n"
        + "\n".join(lines) + "\n\nAll three fields correct, by kind of ticket:\n" + "\n".join(case_lines) + "\n", encoding="utf-8")
    (out_dir / "lab39_finetune_comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_dir / 'lab39_finetune_comparison.txt'}")


if __name__ == "__main__":
    main()
