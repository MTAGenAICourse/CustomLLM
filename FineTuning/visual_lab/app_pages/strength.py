import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import streamlit as st

from common import SAVED, SD_MODEL, blend, image_model, picture_folders

st.title("Strength and guidance scale")
st.caption("Slides 10–14 and 17–19 · Strength is the distance from the start image. Guidance scale is how literally the prompt is followed.")

live = st.toggle("Run it live", key="live_image", disabled=SD_MODEL is None,
                 help="Uses Stable Diffusion on the CPU: one to two minutes per picture.")
if SD_MODEL is None:
    st.info("Live mode needs the Stable Diffusion 1.5 OpenVINO folder of Lab 09. Set SD_MODEL to its path.")

folders = picture_folders()

if not live:
    view = st.segmented_control("Saved run", ["Exercises 1–3: strength", "Exercise 4: variations"], default="Exercises 1–3: strength",
                                required=True, key="saved_view")
    if view == "Exercise 4: variations":
        st.markdown('Prompt **"a castle on a hill, oil painting"** · folder **Van Gogh paintings** · strength **about 0.6** · each picture starts from one random painting, not the blend')
        for i, column in enumerate(st.columns(3)):
            column.image(str(SAVED / f"vangogh_{i}.jpg"), caption=f"Variation {i}", alt=f"Van Gogh variation {i}")
        st.info("Variations 0 and 1 are almost the same: the random choice picked the same painting twice. What did each one keep: the brush strokes, the layout, or both?", title="Ask the class")
        st.stop()
    WHAT = {"0.3": "Close to the blend. The castle is hardly there: the prompt had little say.",
            "0.6": "A castle in the colours and layout of the prints: blue bands, pale paper, open horizon.",
            "0.9": "A new castle print. Only a trace of the folder is left."}
    st.markdown('Saved run of exercises 1–3 · prompt **"a castle on a hill, woodblock print"** · folder **Hokusai prints**')
    value = st.select_slider("Strength", list(WHAT), value="0.6", key="saved_strength")
    a, b, c = st.columns(3)
    with a:
        st.subheader("Start image")
        if "Hokusai prints" in folders:
            st.image(blend(folders["Hokusai prints"]), caption="The blend of the eight prints", alt="Blend of eight Hokusai prints")
        else:
            st.info("Run `python image/download_style_set.py` to see the blend.")
    with b:
        st.subheader(f"Strength {value}")
        st.image(str(SAVED / f"castle_{value}.jpg"), caption=WHAT[value], alt=f"Castle at strength {value}")
    with c:
        st.subheader("Words only")
        st.image(str(SAVED / "castle_words.jpg"), caption="The same prompt, no folder", alt="Castle from the prompt alone")
    st.info("Which colours come from the folder? Where is the horizon? What did the words bring?", title="Ask the class")
    st.stop()

with st.form("generate"):
    prompt = st.text_input("Prompt", "a red sports car", key="prompt")
    choice = st.segmented_control("Reference folder", ["None: words only", *folders], default=list(folders)[0], required=True, key="live_folder")
    x, y, z = st.columns(3)
    strength = x.slider("Strength", 0.1, 1.0, 0.6, 0.1, key="strength", help="Only used with a reference folder")
    guidance = y.slider("Guidance scale", 1.0, 15.0, 7.5, 0.5, key="guidance")
    steps = z.slider("Steps", 4, 30, 20, 2, key="steps", help="Fewer steps are faster and rougher")
    go = st.form_submit_button("Generate", type="primary", icon=":material/brush:", key="go")

history = st.session_state.setdefault("pictures", [])
if go and prompt.strip():
    model = image_model(str(SD_MODEL))
    start_image = blend(folders[choice])[None,] if choice in folders else None
    done = {"step": 0, "total": steps}

    def note(step, total, latent):
        # OpenVINO calls this from its own thread: record the step only. A Streamlit call here would crash the app.
        done.update(step=step + 1, total=total)
        return False                                   # True would stop the generation

    def draw():
        common = dict(guidance_scale=guidance, num_inference_steps=steps, callback=note)
        with model.lock:
            if start_image is not None:
                import openvino as ov
                result = model.generator.img2img_pipe.generate(prompt, ov.Tensor(start_image), strength=strength, **common)
            else:
                result = model.generator.text2img_pipe.generate(prompt, width=512, height=512, **common)
            return np.array(result.data[0])

    start = time.time()
    bar = st.progress(0.0, "Starting...")
    worker = ThreadPoolExecutor(max_workers=1)
    job = worker.submit(draw)
    worker.shutdown(wait=False)
    while not job.done():
        bar.progress(min(done["step"] / done["total"], 1.0), f"Step {done['step']} of {done['total']}")
        time.sleep(0.5)
    picture = job.result()
    label = f"{choice} · strength {strength:.1f} · guidance {guidance:g}" if choice in folders else f"Words only · guidance {guidance:g}"
    bar.empty()
    history.insert(0, (picture, f"{prompt} · {label} · {steps} steps · {time.time() - start:.0f} s"))
    del history[12:]

if history:
    st.subheader("Your pictures, newest first")
    columns = st.columns(3)
    for i, (picture, label) in enumerate(history):
        columns[i % 3].image(picture, caption=label, alt=label)
else:
    st.caption("Change one setting at a time. Your pictures collect here, so you can compare them.")
