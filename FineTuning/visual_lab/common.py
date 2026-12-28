"""Paths, cached data and cached models shared by the pages. The model code itself is the code of the labs."""
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

LAB = Path(__file__).resolve().parent.parent          # the FineTuning folder
SAVED = LAB / "visual_lab" / "saved"
IMAGES = LAB / "image" / "data"
for folder in (LAB, LAB / "image"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

COURSE = Path.home() / "GenAI_APIs_Cloud_Local"       # the other course repository, when it is on this computer
FIELDS = ["product", "severity", "team"]
SYSTEMS = {
    "(a)": "Base model, short prompt",
    "(b)": "Base model, runbook in the prompt",
    "(c)": "Fine-tuned (LoRA), short prompt",
}
KINDS = {"cm_outage": "P1 urgent", "cm_data_loss": "P1 urgent",
         "ds_outage": "P1 urgent", "ds_data_loss": "P1 urgent",
         "sv_breach": "P1 urgent", "sv_sealed_calm": "P1 urgent",
         "cm_degraded": "P2 degraded", "ds_degraded": "P2 degraded",
         "sv_degraded": "P2 degraded", "cm_one_user": "P3 one user",
         "ds_one_pipeline": "P3 one user", "sv_one_user": "P3 one user",
         "cm_question": "P4 questions", "ds_question": "P4 questions",
         "sv_question": "P4 questions", "bill_names_product": "Billing", "bill_question": "Billing",
         "bill_suspended": "Billing", "two_products_cm": "Two products",
         "two_products_ds": "Two products", "two_products_sv": "Two products"}


def find(env_name, *candidates):
    """The path in the environment variable, else the first candidate that exists, else None."""
    if os.getenv(env_name):
        candidates = (Path(os.environ[env_name]),)
    return next((Path(p) for p in candidates if Path(p).exists()), None)


SD_MODEL = find("SD_MODEL", LAB / "stable-diffusion-v1-5-int8-ov", COURSE / "stable-diffusion-v1-5-int8-ov")
QWEN_MODEL = find("QWEN_MODEL", LAB / "Qwen3-0.6B-fp16-ov", COURSE / "Qwen3-0.6B-fp16-ov")
ADAPTER = find("ADAPTER", LAB / "finetune_out" / "triage_lora" / "adapter_model.safetensors",
               COURSE / "CustomLLM" / "finetune_out" / "triage_lora" / "adapter_model.safetensors")


def parse_record(text):
    """The first JSON object in a model answer, or None (the same rule as Lab 39)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        record = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return record if isinstance(record, dict) else None


def all_right(answer, truth):
    record = parse_record(answer)
    return record is not None and all(record.get(f) == truth[f] for f in FIELDS)


@st.cache_data
def saved_answers():
    """The 75 test tickets with the answers of the three systems, saved from a full Lab 39 run."""
    lines = (SAVED / "lab39_outputs.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@st.cache_data
def picture_folders():
    """Reference folder -> its pictures. The two style sets appear after download_style_set.py."""
    names = {"watercolors": "Three watercolours", "hokusai": "Hokusai prints", "vangogh": "Van Gogh paintings"}
    found = {}
    for folder, title in names.items():
        files = sorted(p for p in (IMAGES / folder).glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if files:
            found[title] = [str(p) for p in files]
    return found


@st.cache_data(max_entries=200)
def load_picture(path):
    return np.array(Image.open(path).convert("RGB").resize((512, 512), Image.LANCZOS))


def blend(paths):
    """The start image: the pixel average, as in ReferenceImages.get_style_reference()."""
    return np.mean([load_picture(p).astype(np.float32) for p in paths], axis=0).clip(0, 255).astype(np.uint8)


class Locked:
    """A model and a lock: one generation at a time, also when two browser tabs are open."""

    def __init__(self, **parts):
        self.lock = threading.Lock()
        self.__dict__.update(parts)


@st.cache_resource(show_spinner="Loading Stable Diffusion (first time only)...", max_entries=1)
def image_model(model_dir):
    from image_gen_ov_reference import ReferenceGuidedGenerator
    return Locked(generator=ReferenceGuidedGenerator(model_dir))


@st.cache_resource(show_spinner="Loading Qwen3-0.6B and the adapter (first time only)...", max_entries=1)
def text_model(model_dir, adapter_file):
    import openvino_genai as ov_genai
    on = ov_genai.AdapterConfig(ov_genai.Adapter(adapter_file))
    pipe = ov_genai.LLMPipeline(model_dir, "CPU", adapters=on)
    return Locked(pipe=pipe, tokenizer=pipe.get_tokenizer(), on=on, off=ov_genai.AdapterConfig())


def answer_live(ticket):
    """Yield (system, answer, prompt tokens, seconds) for the three systems of Lab 39."""
    from Custom_lab39_finetune_openvino import SYSTEM, run_system
    model = text_model(str(QWEN_MODEL), str(ADAPTER))
    runbook = (LAB / "documents" / "support_runbook.md").read_text(encoding="utf-8")
    long_prompt = SYSTEM + "\n\nFollow this runbook exactly.\n\n" + runbook
    for name, prompt, adapters in (("(a)", SYSTEM, model.off), ("(b)", long_prompt, model.off), ("(c)", SYSTEM, model.on)):
        with model.lock:
            outputs, tokens, seconds = run_system(model.pipe, model.tokenizer, [ticket], prompt, adapters, 80)
        yield name, outputs[0], round(tokens), seconds
