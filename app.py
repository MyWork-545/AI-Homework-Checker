
import streamlit as st
from PIL import Image
import easyocr
from spellchecker import SpellChecker
import numpy as np

st.set_page_config(
    page_title="AI Homework Checker",
    page_icon="📚",
    layout="centered"
)

st.title("📚 AI Homework Checker")
st.write("Upload your English homework and check spelling mistakes.")

uploaded_file = st.file_uploader(
    "Upload Homework Image",
    type=["jpg", "jpeg", "png"]
)

@st.cache_resource
def load_reader():
    return easyocr.Reader(["en"], gpu=False)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Homework", use_container_width=True)

    if st.button("Check Homework", type="primary"):
        with st.spinner("AI is checking your homework..."):
            reader = load_reader()
            results = reader.readtext(np.array(image))
            spell = SpellChecker()

            st.subheader("Recognized Text")
            mistakes = []

            for box, text, confidence in results:
                st.write(text)

                for word in text.split():
                    clean = "".join(
                        c for c in word if c.isalpha()
                    )

                    if len(clean) > 1 and clean.lower() not in spell:
                        suggestion = spell.correction(clean.lower())

                        mistakes.append(
                            (clean, suggestion)
                        )

            st.subheader("Spelling Mistakes")

            if mistakes:
                for wrong, correct in mistakes:
                    st.error(f"{wrong} → {correct}")
            else:
                st.success("No possible spelling mistakes found.")

            st.info(
                "Please review the suggestions. "
                "Handwriting recognition may sometimes misread words."
            )

            st.success("Checking completed!")
