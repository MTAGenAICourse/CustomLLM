import pandas as pd
import streamlit as st

from common import FIELDS, KINDS, SYSTEMS, all_right, parse_record, saved_answers

st.title("Scoreboard: 75 tickets the model never saw")
st.caption("Slides 28–30 · A ticket counts only when product, severity and team are all right. Saved from a full Lab 39 run.")

data = saved_answers()
SHORT = {"(a)": "(a) short prompt", "(b)": "(b) runbook", "(c)": "(c) LoRA"}
for column, name in zip(st.columns(3), SYSTEMS):
    right = sum(all_right(r[name], r["truth"]) for r in data)
    column.metric(f"{name} {SYSTEMS[name]}", f"{right / len(data):.0%}", f"{right} of {len(data)} tickets", delta_color="off", delta_arrow="off", border=True)

st.subheader("By kind of ticket")
rows = []
for kind in dict.fromkeys(KINDS.values()):
    group = [r for r in data if KINDS[r["case"]] == kind]
    for name in SYSTEMS:
        rows.append({"Kind": f"{kind} ({len(group)})", "System": SHORT[name],
                     "Fully right, %": round(100 * sum(all_right(r[name], r["truth"]) for r in group) / len(group))})
st.bar_chart(pd.DataFrame(rows), x="Kind", y="Fully right, %", color="System", stack=False, sort=False, horizontal=True, height=420,
             alt="Share of tickets fully right, by kind and system")

st.subheader("Read the errors")
name = st.segmented_control("System", list(SYSTEMS), default="(c)", format_func=lambda n: f"{n} {SYSTEMS[n]}", required=True, key="system")
wrong = []
for r in data:
    if not all_right(r[name], r["truth"]):
        record = parse_record(r[name]) or {}
        wrong.append({"Kind": KINDS[r["case"]], "Ticket": r["ticket"], "Wrong field": ", ".join(f for f in FIELDS if record.get(f) != r["truth"][f]),
                      "Model": " · ".join(str(record.get(f, "missing")) for f in FIELDS), "Correct": " · ".join(r["truth"][f] for f in FIELDS)})
st.markdown(f"**{len(wrong)} of {len(data)}** tickets are not fully right.")
st.dataframe(pd.DataFrame(wrong), hide_index=True, width="stretch", column_config={"Ticket": st.column_config.TextColumn(width="large")}, alt="Tickets with errors")
st.info("One ticket is 1.3 points, and the test tickets come from the same generator as the training tickets.", title="Read these numbers with care")
