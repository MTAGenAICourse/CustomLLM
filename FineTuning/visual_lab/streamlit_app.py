"""Visual lab for the fine-tuning lecture. Run it from the FineTuning folder:

    streamlit run visual_lab/streamlit_app.py

Every page works at once from saved results. Two pages can also run the models live (switch "Run it live").
"""
import streamlit as st

st.set_page_config(page_title="Fine-tuning visual lab", page_icon=":material/tune:", layout="wide")

page = st.navigation(
    {
        "Part 1: images": [
            st.Page("app_pages/mood_board.py", title="Mood board", icon=":material/photo_library:", default=True),
            st.Page("app_pages/strength.py", title="Strength and guidance", icon=":material/tune:"),
        ],
        "Part 2: text": [
            st.Page("app_pages/lora_size.py", title="LoRA size", icon=":material/compress:"),
            st.Page("app_pages/tickets.py", title="One ticket, three answers", icon=":material/confirmation_number:"),
            st.Page("app_pages/scoreboard.py", title="Scoreboard", icon=":material/bar_chart:"),
        ],
    }
)
page.run()
