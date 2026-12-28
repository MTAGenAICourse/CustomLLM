from pathlib import Path

import streamlit as st

from common import blend, picture_folders

st.title("Mood board: what does the folder become?")
st.caption("Slides 7–9 · The script blends all reference pictures into one start image. Click pictures on and off and watch.")

folders = picture_folders()
if "Hokusai prints" not in folders:
    st.info("For the Hokusai and Van Gogh sets, run `python image/download_style_set.py` once and restart the app.")

title = st.segmented_control("Reference folder", list(folders), default=list(folders)[0], required=True, key="folder")
files = folders[title]
names = {Path(p).stem.replace("_", " "): p for p in files}
chosen = st.pills("Pictures in the blend", list(names), selection_mode="multi", default=list(names), key=f"chosen_{title}")

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Your folder")
    columns = st.columns(4)
    for i, (name, path) in enumerate(names.items()):
        columns[i % 4].image(path, caption=name + ("" if name in chosen else " (off)"), alt=name)
with right:
    st.subheader("The start image")
    if chosen:
        st.image(blend([names[n] for n in chosen]), width="stretch", alt="Pixel average of the chosen pictures",
                 caption=f"The pixel average of {len(chosen)} picture{'s' if len(chosen) > 1 else ''}")
    else:
        st.warning("Choose at least one picture.")

st.info("One picture: you see it as it is. Add pictures with different compositions and the blend turns to fog. "
        "Colours survive, brush strokes do not. A style is not the average of the pixels.", title="What to notice")
