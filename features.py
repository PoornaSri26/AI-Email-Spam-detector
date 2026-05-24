import re
import nltk
from nltk.stem import PorterStemmer
import numpy as np

stemmer = PorterStemmer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    words = text.split()
    words = [stemmer.stem(word) for word in words]
    return ' '.join(words)

def clean_text_series(series):
    if hasattr(series, 'apply'):
        return series.apply(clean_text)
    else:
        return [clean_text(text) for text in series]

def extract_numeric_features(series):
    features = []
    for text in series:
        length = len(text)
        upper_count = sum(1 for c in text if c.isupper())
        upper_ratio = upper_count / (length + 1e-5)
        exclam_count = text.count('!')
        digit_count = sum(1 for c in text if c.isdigit())
        word_count = len(text.split())
        avg_word_len = length / (word_count + 1e-5)
        special_chars = len(re.findall(r'[^a-zA-Z0-9\s]', text))
        features.append([length, upper_ratio, exclam_count, digit_count,
                         word_count, avg_word_len, special_chars, upper_count])
    return np.array(features)
