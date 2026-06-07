"""Tokenizer Module - Multi-level tokenization for financial text"""
from typing import List
from transformers import AutoTokenizer
from nltk.tokenize import word_tokenize, sent_tokenize


class FinancialTokenizer:
    """Multi-level tokenization for financial text"""

    def __init__(self, use_transformer: bool = False):
        self.use_transformer = use_transformer
        if use_transformer:
            self.tokenizer = AutoTokenizer.from_pretrained('ProsusAI/finbert')

    def sentence_tokenize(self, text: str) -> List[str]:
        """Split text into sentences"""
        return sent_tokenize(text)

    def word_tokenize(self, text: str) -> List[str]:
        """Split text into words"""
        return word_tokenize(text)

    def subword_tokenize(self, text: str) -> List[str]:
        """Subword tokenization using transformer tokenizer"""
        if not self.use_transformer:
            raise ValueError("Transformer tokenizer not initialized")
        return self.tokenizer.tokenize(text)

    def get_token_ids(self, text: str) -> List[int]:
        """Convert text to token IDs for model input"""
        if not self.use_transformer:
            raise ValueError("Transformer tokenizer not initialized")
        return self.tokenizer.encode(text, add_special_tokens=True)
