# app.py
import streamlit as st
from sentiment_and_gen import detect_sentiment, generate_text

st.set_page_config(page_title="AI Sentiment Text Generator", layout="centered")

st.title("AI Text Generator — Sentiment-aware")
st.markdown("Enter a prompt. The app detects sentiment and generates a paragraph aligned to that sentiment.")

with st.form("input_form"):
    user_prompt = st.text_area("Prompt", value="Write something about the future of remote work.", height=120)
    col1, col2 = st.columns(2)
    with col1:
        manual_sentiment = st.selectbox("Manual sentiment (optional)", ["Auto-detect", "positive", "negative", "neutral"])
    with col2:
        max_words = st.slider("Max words", min_value=20, max_value=400, value=120, step=10)
    temperature = st.slider("Creativity (temperature)", min_value=0.2, max_value=1.5, value=0.9)
    submit = st.form_submit_button("Generate")

if submit:
    if not user_prompt or user_prompt.strip() == "":
        st.warning("Please enter a prompt.")
    else:
        detected, conf = detect_sentiment(user_prompt)
        st.write(f"**Detected sentiment:** `{detected}` (confidence: {conf:.2f})")
        if manual_sentiment != "Auto-detect":
            sentiment_to_use = manual_sentiment
            st.info(f"Using manually selected sentiment: **{sentiment_to_use}**")
        else:
            sentiment_to_use = detected

        with st.spinner("Generating..."):
            out = generate_text(user_prompt,
                                sentiment=sentiment_to_use,
                                max_words=max_words,
                                temperature=temperature)
        st.subheader("Generated text")
        st.write(out["generated_text"])
        st.markdown("---")
        st.caption(f"Sentiment used: {out['sentiment_used']}")
