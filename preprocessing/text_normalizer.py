"""Text Normalizer Module - Advanced text normalization for financial content"""
from typing import List
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords


class TextNormalizer:
    """Advanced text normalization for financial content"""

    def __init__(self, remove_stopwords: bool = True):
        self.remove_stopwords = remove_stopwords
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.financial_keep_words = {
            'up', 'down', 'above', 'below', 'more', 'less',
            'gain', 'loss', 'high', 'low', 'rise', 'fall',
            'buy', 'sell', 'bull', 'bear', 'not', 'no'
        }
        self.stop_words = self.stop_words - self.financial_keep_words

    def remove_stopwords_func(self, tokens: List[str]) -> List[str]:
        """Remove stopwords while preserving important financial terms"""
        if not self.remove_stopwords:
            return tokens
        return [token for token in tokens if token not in self.stop_words]

    def lemmatize(self, tokens: List[str]) -> List[str]:
        """Lemmatize tokens to base form"""
        return [self.lemmatizer.lemmatize(token) for token in tokens]

    def normalize(self, tokens: List[str]) -> List[str]:
        """Complete normalization pipeline"""
        tokens = self.remove_stopwords_func(tokens)
        tokens = self.lemmatize(tokens)
        return tokens
