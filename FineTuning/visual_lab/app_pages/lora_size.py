import pandas as pd
import streamlit as st

TOTAL = 596_049_920          # weights of Qwen3-0.6B
LAYERS = 28
SHAPES = {"q_proj": (1024, 2048), "k_proj": (1024, 1024), "v_proj": (1024, 1024), "o_proj": (2048, 1024)}   # in, out

st.title("How small is a LoRA adapter?")
st.caption("Slides 24–26 · Each chosen layer gets two small matrices, A and B. Only they are trained. Move the rank and watch.")

left, right = st.columns([1, 2], gap="large")
with left:
    rank = st.select_slider("Rank r", [1, 2, 4, 8, 16, 32, 64], value=16, key="rank", help="Lab 38 uses 16")
    layers = st.pills("Layers that get an adapter", list(SHAPES), selection_mode="multi", default=list(SHAPES), key="layers")
trained = sum(rank * (SHAPES[name][0] + SHAPES[name][1]) for name in layers) * LAYERS
with right:
    a, b, c = st.columns(3)
    a.metric("Trained weights", f"{trained:,}", border=True)
    b.metric("Share of the model", f"{trained / (TOTAL + trained):.2%}", border=True)
    c.metric("Adapter file, about", f"{trained * 4 / 1e6:.1f} MB", border=True)

st.subheader("Weights to train")
st.bar_chart(pd.DataFrame({"What you train": ["All weights", "Only LoRA"], "Million weights": [TOTAL / 1e6, trained / 1e6]}),
             x="What you train", y="Million weights", horizontal=True, height=180, color="#0EA5A4", alt="Weights trained by full fine-tuning and by LoRA")

st.subheader("One layer up close: v_proj")
x, y = st.columns(2)
with x.container(border=True):
    st.markdown("**W, frozen**")
    st.latex(r"1024 \times 1024 = 1{,}048{,}576")
with y.container(border=True):
    st.markdown("**A and B, trained**")
    st.latex(rf"{rank} \times 1024 + 1024 \times {rank} = {rank * 2048:,}".replace(",", "{,}"))
st.info("The base model stays as it is. The adapter is a small file you plug in and out, like sticky notes in a textbook.", title="Remember")
