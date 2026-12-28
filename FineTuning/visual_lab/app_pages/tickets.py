import streamlit as st

from common import ADAPTER, FIELDS, QWEN_MODEL, SYSTEMS, all_right, answer_live, parse_record, saved_answers

st.title("One ticket, three answers")
st.caption("Slides 23, 27 and 30 · The same small model three times: as it is, with the 916-token runbook in its prompt, and with the LoRA adapter.")

data = saved_answers()
ready = QWEN_MODEL is not None and ADAPTER is not None
live = st.toggle("Run it live", key="live_text", disabled=not ready, help="Runs Qwen3-0.6B on the CPU: a few seconds per answer.")
if not ready:
    st.info("Live mode needs Qwen3-0.6B-fp16-ov and the adapter of Lab 38. Set QWEN_MODEL and ADAPTER to their paths.")

PICKS = {"Calm data loss": "ds_data_loss", "Outage": "cm_outage", "Billing question that names a product": "bill_names_product",
         "Sealed vault, calm customer": "sv_sealed_calm", "Several users, no workaround": "cm_degraded"}
OWN = "Write your own"


def show(column, name, answer, truth, note=""):
    with column.container(border=True, height="stretch"):
        st.markdown(f"**{name} {SYSTEMS[name]}**")
        record = parse_record(answer)
        if record is None:
            st.error("No valid JSON", icon=":material/error:")
        else:
            for field in FIELDS:
                value = str(record.get(field, "missing"))
                if truth is None:
                    st.markdown(f"{field}: **{value}**")
                elif value == truth[field]:
                    st.markdown(f":green[:material/check: {field}: **{value}**]")
                else:
                    st.markdown(f":red[:material/close: {field}: **{value}**]")
        if truth is not None:
            st.badge("Fully right" if all_right(answer, truth) else "Not right", color="green" if all_right(answer, truth) else "red")
        if note:
            st.caption(note)
        with st.expander("Raw answer"):
            st.code(answer, language=None, wrap_lines=True)


options = [*PICKS, *([OWN] if live else [])]
pick = st.segmented_control("Ticket", options, default=options[0], required=True, key=f"pick_{live}")
if pick == OWN:
    ticket = st.text_area("Your ticket", "Hi, our DataSync pipeline has been a bit slow for three of us since this morning. No rush.", key="own_ticket")
    truth, row = None, None
else:
    rows = [r for r in data if r["case"] == PICKS[pick]]
    number = st.pills("Example", range(1, len(rows) + 1), default=1, required=True, key=f"example_{pick}") if len(rows) > 1 else 1
    row = rows[number - 1]
    ticket, truth = row["ticket"], row["truth"]
    st.markdown("> " + ticket.replace("\n", " "))

if truth:
    with st.expander("Show the correct record (ask the class first)", icon=":material/visibility:"):
        st.markdown(" · ".join(f"{f}: **{truth[f]}**" for f in FIELDS))
else:
    st.caption("There is no correct record for your own ticket: judge the answers with documents/support_runbook.md.")

if not live:
    if st.toggle("Show the three answers", key="reveal", bind="query-params"):
        for column, name in zip(st.columns(3), SYSTEMS):
            show(column, name, row[name], truth)
        st.caption("Saved answers of a full Lab 39 run.")
elif st.button("Ask the three systems", type="primary", icon=":material/play_arrow:", key="ask", disabled=not ticket.strip()):
    with st.spinner("Answering..."):
        for column, (name, answer, tokens, seconds) in zip(st.columns(3), answer_live(ticket)):
            show(column, name, answer, truth, f"{tokens} prompt tokens · {seconds:.1f} s")
