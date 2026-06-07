"""Text Vectorizer Module - Multiple vectorization strategies"""
import numpy as np
from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer


class TextVectorizer:
    """Multiple vectorization strategies for financial text"""

    def __init__(self, method: str = 'tfidf'):
        self.method = method
        self.vectorizer = None
        self.vocab = None

    def fit_tfidf(self, documents: List[str], max_features: int = 1000):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8,
            stop_words='english'
        )
        self.vectorizer.fit(documents)
        self.vocab = self.vectorizer.vocabulary_
        return self

    def fit_bow(self, documents: List[str], max_features: int = 1000):
        self.vectorizer = CountVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            min_df=2,
            stop_words='english'
        )
        self.vectorizer.fit(documents)
        self.vocab = self.vectorizer.vocabulary_
        return self

    def transform(self, documents: List[str]) -> np.ndarray:
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted.")
        return self.vectorizer.transform(documents).toarray()

    def get_top_terms(self, document: str, n: int = 10) -> List[Tuple[str, float]]:
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted.")
        vector = self.vectorizer.transform([document]).toarray()[0]
        indices = np.argsort(vector)[::-1][:n]
        feature_names = self.vectorizer.get_feature_names_out()
        return [(feature_names[i], vector[i]) for i in indices if vector[i] > 0]
