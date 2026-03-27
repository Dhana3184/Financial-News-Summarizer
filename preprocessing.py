import re
import string
import nltk

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

def clean_text(text):
    if not text:
        return ""
    
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'www\S+', '', text)
   
    punctuation_to_remove = string.punctuation.replace('.', '').replace('?', '').replace('!', '')
    text = text.translate(str.maketrans('', '', punctuation_to_remove))
    return text.strip()

