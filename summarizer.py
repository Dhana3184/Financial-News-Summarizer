from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords
from collections import Counter
import re
import nltk
import math

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

STOP_WORDS = set(stopwords.words('english'))

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_summarizer = None

def get_summarizer():
    global _summarizer
    if _summarizer is None:
        try:
            from transformers import pipeline
            logger.info("Loading BART-large-CNN model...")
            # Using a smaller model...
            _summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.warning(f"Failed to load transformer model: {e}. Falling back to extractive method.")
            _summarizer = "fallback"
    return _summarizer

def score_sentence(sentence, word_scores):
    score = 0
    words = re.findall(r'\b\w+\b', sentence.lower())
    for word in words:
        if word not in STOP_WORDS:
            score += word_scores.get(word, 0)
    return score / len(words) if words else 0

def extractive_summarize(text, num_sentences=3):
    """Fallback extractive summarization method."""
    sentences = sent_tokenize(text)
    if len(sentences) <= num_sentences:
        return text

    # Word frequency scoring
    words = re.findall(r'\b\w+\b', text.lower())
    word_freq = Counter(w for w in words if w not in STOP_WORDS and len(w) > 2)
    
    total_freq = sum(word_freq.values())
    if total_freq == 0: return text[:200]
    
    word_scores = {word: (freq / total_freq) for word, freq in word_freq.items()}
    
    # Score sentences
    scored_sentences = []
    for i, sent in enumerate(sentences):
        score = score_sentence(sent, word_scores)
        scored_sentences.append((i, score))
    
    scored_sentences.sort(key=lambda x: x[1], reverse=True)
    
    selected_indices = sorted([idx for idx, _ in scored_sentences[:num_sentences]])
    return ' '.join([sentences[i] for i in selected_indices])

def summarize_text(text, num_sentences=3):
    if not text or len(text) < 50:
        return text if text else "No text provided."

    model = get_summarizer()
    
    if model == "fallback" or model is None:
        return extractive_summarize(text, num_sentences)
    
    try:
        # Dynamic max_length and min_length
        input_length = len(text.split())
        max_len = min(150, max(30, int(input_length * 0.5)))
        min_len = min(20, int(max_len * 0.3))
        
        summary_list = model(text, max_length=max_len, min_length=min_len, do_sample=False)
        return summary_list[0]['summary_text']
    except Exception as e:
        logger.error(f"Error during summarization: {e}")
        return extractive_summarize(text, num_sentences)


