import streamlit as st
from rag_pipeline import (
    detect_intent_llm,
    generate_metadata,
    answer_question
)

st.set_page_config(
    page_title="Project Knowledge Assistant",
    layout="centered"
)

st.title("🤖 Project Knowledge Assistant")
st.write(
    "Ask anything about the project. "
    "If you request metadata, it will be generated automatically."
)

user_input = st.text_area(
    "Ask a question or request metadata",
    placeholder="e.g. Generate metadata for this project OR What technologies are used?",
    height=100
)

if st.button("Submit"):
    with st.spinner("Processing your request..."):
        intent = detect_intent_llm(user_input)

        # -----------------------------
        # METADATA PATH
        # -----------------------------
        if intent == "metadata":
            raw_text = generate_metadata(user_input)

            st.success("Metadata Generated")
            st.markdown(f"```\n{raw_text}\n```")

        # -----------------------------
        # Q&A PATH
        # -----------------------------
        else:
            answer = answer_question(user_input)
            st.write(answer)


