import streamlit as st
from preprocessing import clean_text
from summarizer import summarize_text

st.set_page_config(page_title="Financial News Summarizer", page_icon="📈", layout="wide")

st.title("📈 Financial News Summarizer")
st.markdown("Enter financial news article below to get a concise summary powered by BART-large-CNN.")

with st.sidebar:
    st.header("Instructions")
    st.info("""
    - Paste news article text.
    - Max input: ~1000 chars (model limit).
    - Click Summarize for instant results.
    """)

input_text = st.text_area(
    "Enter News Article:", 
    height=300,
    placeholder="Paste your financial news here..."
)

if st.button("🔍 Summarize", type="primary", use_container_width=True):
    if not input_text.strip():
        st.error("Please enter some text to summarize.")
    else:
        with st.spinner("Cleaning text and generating summary..."):
            cleaned = clean_text(input_text)
            if not cleaned:
                st.warning("Cleaned text is empty. Please check input.")
            else:
                summary = summarize_text(cleaned)
                st.subheader("📝 Summary:")
                st.success(summary)
                st.markdown("---")
                st.caption("Powered by Hugging Face Transformers (BART-large-CNN)")

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: grey;'>Fixed and improved by BLACKBOXAI</p>", unsafe_allow_html=True)

