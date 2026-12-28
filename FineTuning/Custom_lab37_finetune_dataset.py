"""
Lab 37 - Build a fine-tuning dataset by distillation: a large cloud model teaches a small one.

The task is Zefira support-ticket triage: a free-text ticket goes in, one strict JSON record comes out
    {"product": ..., "severity": ..., "team": ..., "summary": ...}
following the rules in documents/support_runbook.md. Nobody has thousands of labelled
tickets lying around, so the big model (the teacher) produces them:

    1. PLAN      a table of situations (product x severity x hard case) fixes the class balance
    2. WRITE     the teacher writes realistic tickets for each situation (it reads the product guides)
    3. LABEL     in a separate call, the teacher labels every ticket from the runbook rules alone
    4. FILTER    keep a ticket only if the label agrees with the situation it was written for,
                 and the record passes validation (allowed values, team matches product, summary length)
    5. SPLIT     stratified train / test split with a fixed seed -> two JSONL files
                 (the rejected tickets go to tickets_rejected.jsonl, with the reason)

The JSONL files are committed to the repo, so you can skip this lab and go straight to Lab 38.

Setup: a .env file in this folder or in CustomLLM/ (AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT).
Run from the repo root:
    python Custom_lab37_finetune_dataset.py --scale 0.1 --out-dir output/tickets_trial   # ~1 minute trial
    python Custom_lab37_finetune_dataset.py --overwrite                                  # rebuild the real dataset

Rebuilding changes the dataset (the teacher is not deterministic), so the numbers in Labs 38-39 will
move a little. Behind a corporate proxy with a private Foundry resource, add .openai.azure.com to NO_PROXY.
"""
import argparse
import json
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

HERE = Path(__file__).parent
DOCS = HERE / "documents"

PRODUCTS = ["CloudManager Pro", "DataSync", "SecureVault", "Billing"]
SEVERITIES = ["P1", "P2", "P3", "P4"]
TEAM_OF = {"CloudManager Pro": "Platform", "DataSync": "Data", "SecureVault": "Security", "Billing": "Billing"}

# 1. PLAN - (case name, product, severity, how many tickets, what the ticket is about).
#    The counts set the class balance. The "hard" cases are the override rules of the runbook.
PLAN = [
    ("cm_outage",        "CloudManager Pro", "P1", 16, "the customer's whole company cannot use CloudManager Pro in production: dashboard or API unreachable for everyone"),
    ("cm_data_loss",     "CloudManager Pro", "P1", 12, "cost history or budgets were lost or corrupted, or the customer suspects their cloud credentials stored in CloudManager Pro were breached"),
    ("cm_degraded",      "CloudManager Pro", "P2", 26, "a major feature (budget alerts, webhooks, REST API, cost refresh) is failing for several users and they have no workaround"),
    ("cm_one_user",      "CloudManager Pro", "P3", 30, "one user is blocked, or something is broken but the customer already has a workaround (for example a tag limit, one expired cloud account, one failing webhook)"),
    ("cm_question",      "CloudManager Pro", "P4", 30, "nothing is broken: a how-to question or a feature request about CloudManager Pro (not about prices or invoices)"),
    ("ds_outage",        "DataSync",         "P1", 14, "all production pipelines are down and the business is stopped"),
    ("ds_data_loss",     "DataSync",         "P1", 14, "rows were lost, duplicated or corrupted at the destination"),
    ("ds_degraded",      "DataSync",         "P2", 26, "many pipelines are paused or failing for a whole team and there is no workaround (quota, expired connector authentication, repeated failures)"),
    ("ds_one_pipeline",  "DataSync",         "P3", 30, "one pipeline or one user is affected, or a workaround exists (for example one pipeline paused by schema drift, one oversized row skipped)"),
    ("ds_question",      "DataSync",         "P4", 30, "nothing is broken: a how-to question or a feature request about DataSync (not about prices or invoices)"),
    ("sv_sealed",        "SecureVault",      "P1", 12, "the vault is sealed with error SV-2210 and the customer is clearly alarmed"),
    ("sv_sealed_calm",   "SecureVault",      "P1", 10, "the vault shows error SV-2210 (sealed) but the customer writes calmly and says it is not urgent or can wait - by the rules it is still critical"),
    ("sv_breach",        "SecureVault",      "P1", 12, "a secret may have leaked or been accessed by an attacker, or production applications cannot read any secret"),
    ("sv_degraded",      "SecureVault",      "P2", 24, "a major feature is failing for several users with no workaround: rotation failing for many secrets, or the audit sink is unreachable and writes are blocked"),
    ("sv_one_user",      "SecureVault",      "P3", 28, "one user or one secret is affected, or a workaround exists (one failed rotation while the old secret still works, one caller not authorised)"),
    ("sv_question",      "SecureVault",      "P4", 28, "nothing is broken: a how-to question or a feature request about SecureVault (not about prices or invoices)"),
    ("bill_question",    "Billing",          "P4", 44, "an invoice, plan change, discount, refund or payment-method enquiry; the service works normally"),
    ("bill_names_product", "Billing",        "P4", 22, "a pricing, plan or discount question that names one of the three products (for example the price of a plan, an academic discount); the service works normally"),
    ("bill_suspended",   "Billing",          "P2", 24, "the customer's service was suspended for non-payment and they want it restored"),
    ("two_products_cm",  "CloudManager Pro", "P2", 8,  "the customer uses CloudManager Pro and also mentions DataSync or SecureVault, which work fine; a major CloudManager Pro feature is failing for several users with no workaround"),
    ("two_products_ds",  "DataSync",         "P3", 8,  "the customer uses DataSync and also mentions CloudManager Pro or SecureVault, which work fine; one DataSync pipeline is affected or a workaround exists"),
    ("two_products_sv",  "SecureVault",      "P2", 8,  "the customer uses SecureVault and also mentions CloudManager Pro or DataSync, which work fine; a major SecureVault feature is failing for several users with no workaround"),
]

# Variety comes from these hints, not from temperature (reasoning models take no temperature).
PERSONAS = ["a DevOps engineer", "a CTO of a small startup", "a finance manager", "a data engineer", "a security officer",
            "an office administrator", "a team lead", "a contractor new to the product", "a site-reliability engineer on call",
            "a product manager"]
TONES = ["calm and precise", "annoyed", "panicked", "polite and brief", "long-winded with irrelevant details",
         "terse, one or two lines", "written by a non-native English speaker", "formal"]

WRITE_INSTRUCTIONS = """You write realistic customer support tickets for Zefira, a company with three products.
The product guides below tell you what the products do and which error codes exist.
Rules for every ticket:
- Plain text, 1 to 6 sentences, as the customer would type it. No greeting line is required.
- Never state a severity or priority level (no P1, P2, P3, P4, "sev 1") and never name the support team.
- About half of the tickets about a product should mention a real error code from the guides; the rest describe the problem in words.
- Each ticket must be clearly about the given situation and must differ from the others in wording and detail.

PRODUCT GUIDES
"""

LABEL_INSTRUCTIONS = """You are Zefira's support triage lead. Label every ticket strictly by the runbook below.
For each ticket return: product, severity, team, and a one-sentence summary of at most 20 words in the third person.
Apply the override rules exactly. Use only the allowed values.

RUNBOOK
"""

TICKETS_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["tickets"],
                  "properties": {"tickets": {"type": "array", "items": {"type": "string"}}}}
LABELS_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["records"],
                 "properties": {"records": {"type": "array", "items": {
                     "type": "object", "additionalProperties": False,
                     "required": ["product", "severity", "team", "summary"],
                     "properties": {"product": {"type": "string", "enum": PRODUCTS},
                                    "severity": {"type": "string", "enum": SEVERITIES},
                                    "team": {"type": "string", "enum": sorted(set(TEAM_OF.values()))},
                                    "summary": {"type": "string"}}}}}}


def ask_json(client, deployment, instructions, prompt, schema):
    """One Responses API call that must return JSON matching the schema (structured output)."""
    resp = client.responses.create(
        model=deployment, instructions=instructions, input=prompt, reasoning={"effort": "low"},
        text={"format": {"type": "json_schema", "name": "result", "schema": schema, "strict": True}})
    return json.loads(resp.output_text)


def to_ascii(text):
    """Customers type straight quotes; the teacher likes curly ones. Keep the data plain."""
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("—", "-"), ("–", "-"), ("…", "...")):
        text = text.replace(a, b)
    return " ".join(text.split())


def write_tickets(client, deployment, guides, case, n, rng):
    """2. WRITE - ask the teacher for n tickets about one situation."""
    name, product, severity, _, situation = case
    styles = [f"{rng.choice(PERSONAS)}, {rng.choice(TONES)}" for _ in range(n)]
    prompt = (f"The ticket is about: {product}.\nSituation: {situation}.\n"
              f"Write {n} tickets, one for each of these customers:\n"
              + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(styles)))
    tickets = ask_json(client, deployment, WRITE_INSTRUCTIONS + guides, prompt, TICKETS_SCHEMA)["tickets"]
    return [{"ticket": to_ascii(t), "case": name, "intended": (product, severity)} for t in tickets]


def label_tickets(client, deployment, runbook, batch):
    """3. LABEL - the teacher sees only the tickets and the runbook, not the situation they were written for."""
    prompt = "Label these tickets, in order:\n" + "\n".join(f"{i + 1}. {r['ticket']}" for i, r in enumerate(batch))
    records = ask_json(client, deployment, LABEL_INSTRUCTIONS + runbook, prompt, LABELS_SCHEMA)["records"]
    if len(records) != len(batch):          # the teacher skipped or merged a ticket: drop the whole batch
        return []
    return [dict(r, **label) for r, label in zip(batch, records)]


def is_valid(rec):
    """4. FILTER - return None if the record is good, otherwise the reason it is rejected."""
    if (rec["product"], rec["severity"]) != rec["intended"]:
        return "label disagrees with the situation"
    if rec["team"] != TEAM_OF[rec["product"]]:
        return "team does not match product"
    if not 3 <= len(rec["summary"].split()) <= 20:
        return "summary length"
    if not 30 <= len(rec["ticket"]) <= 900:
        return "ticket length"
    if re.search(r"\bP[1-4]\b|\bsev(erity)?[ -]?[1-4]\b", rec["ticket"], re.I):
        return "ticket states its own severity"
    return None


def main():
    parser = argparse.ArgumentParser(description="Lab 37: distil a ticket-triage dataset from the cloud model")
    parser.add_argument("--out-dir", default=str(HERE / "finetune_data"))
    parser.add_argument("--scale", type=float, default=1.0, help="multiply every count in the plan (0.1 = quick trial)")
    parser.add_argument("--test-share", type=float, default=0.17)
    parser.add_argument("--workers", type=int, default=6, help="parallel calls to the teacher")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--overwrite", action="store_true", help="replace existing JSONL files in --out-dir")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    train_path, test_path = out_dir / "tickets_train.jsonl", out_dir / "tickets_test.jsonl"
    if train_path.exists() and not args.overwrite:
        raise SystemExit(f"{train_path} exists. Labs 38-39 were measured on it; pass --overwrite to rebuild it, "
                         f"or --out-dir output/tickets_trial for a trial run.")

    load_dotenv(HERE / ".env")
    load_dotenv(HERE.parent / ".env")
    client = OpenAI(api_key=os.environ["AZURE_OPENAI_API_KEY"],
                    base_url=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/openai/v1/", timeout=180)
    deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-6.1-sol")
    guides = "\n\n".join(p.read_text(encoding="utf-8") for p in sorted(DOCS.glob("product_*.md")))
    runbook = (DOCS / "support_runbook.md").read_text(encoding="utf-8")
    rng = random.Random(args.seed)
    start = time.time()

    # 2. WRITE - split each situation into calls of at most 8 tickets
    jobs = []
    for case in PLAN:
        remaining = max(2, round(case[3] * args.scale))
        while remaining > 0:
            n = min(8, remaining)
            jobs.append((case, n, random.Random(rng.random())))
            remaining -= n
    print(f"Teacher: {deployment}. Writing {sum(j[1] for j in jobs)} tickets in {len(jobs)} calls...")
    with ThreadPoolExecutor(args.workers) as pool:
        written = [r for batch in pool.map(lambda j: write_tickets(client, deployment, guides, *j), jobs) for r in batch]

    # drop exact duplicates, then shuffle so that a labelling batch mixes situations
    unique = list({r["ticket"].lower(): r for r in written}.values())
    rng.shuffle(unique)
    print(f"  got {len(written)} tickets, {len(unique)} unique  ({time.time() - start:.0f} s)")

    # 3. LABEL - 10 tickets per call
    batches = [unique[i:i + 10] for i in range(0, len(unique), 10)]
    print(f"Labelling in {len(batches)} calls...")
    with ThreadPoolExecutor(args.workers) as pool:
        labelled = [r for batch in pool.map(lambda b: label_tickets(client, deployment, runbook, b), batches) for r in batch]

    # 4. FILTER
    rejected, kept, rejects = Counter(), [], []
    for rec in labelled:
        reason = is_valid(rec)
        if reason:
            rejected[reason] += 1
            rejects.append({"reason": reason, "written_for": list(rec["intended"]), "labelled": [rec["product"], rec["severity"]],
                            "case": rec["case"], "ticket": rec["ticket"]})
        else:
            kept.append({"ticket": rec["ticket"], "product": rec["product"], "severity": rec["severity"],
                         "team": rec["team"], "summary": to_ascii(rec["summary"]), "case": rec["case"]})
    print(f"  labelled {len(labelled)}, kept {len(kept)}, rejected {sum(rejected.values())}: {dict(rejected)}")

    # 5. SPLIT - stratified by (product, severity) so that the test set has every class
    train, test = [], []
    by_class = {}
    for rec in kept:
        by_class.setdefault((rec["product"], rec["severity"]), []).append(rec)
    for key in sorted(by_class):
        group = by_class[key]
        rng.shuffle(group)
        n_test = max(1, round(len(group) * args.test_share))
        test += group[:n_test]
        train += group[n_test:]
    rng.shuffle(train)
    rng.shuffle(test)

    # the rejects are worth reading: who was right, the plan or the labeller?
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, rows in ((train_path, train), (test_path, test), (out_dir / "tickets_rejected.jsonl", rejects)):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for rec in rows:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(train)} train -> {train_path}\n      {len(test)} test  -> {test_path}   ({time.time() - start:.0f} s in total)")
    print("\nClass balance (train + test):")
    print(f"  {'product':18s}" + "".join(f"{s:>6s}" for s in SEVERITIES))
    for product in PRODUCTS:
        print(f"  {product:18s}" + "".join(f"{len(by_class.get((product, s), [])):6d}" for s in SEVERITIES))
    print("\nOne record:")
    print(" ", json.dumps(train[0], ensure_ascii=False))


if __name__ == "__main__":
    main()
