"""Text Cleaner Module - Financial news text cleaning"""
import re
import string
from typing import List


class TextCleaner:
    """Comprehensive text cleaning for financial news"""

    def __init__(self):
        self.url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[\$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.ticker_pattern = re.compile(r'\$[A-Z]{1,5}')
        self.mention_pattern = re.compile(r'@\w+')

    def remove_urls(self, text: str) -> str:
        """Remove URLs from text"""
        return self.url_pattern.sub("", text)

    def remove_special_chars(self, text: str) -> str:
        """Remove special characters while preserving important symbols"""
        allowed = string.ascii_letters + string.digits + ' .,!?\$#'
        return "".join(char for char in text if char in allowed)

    def normalize_whitespace(self, text: str) -> str:
        """Normalize multiple spaces to single space"""
        return ' '.join(text.split())

    def extract_tickers(self, text: str) -> List[str]:
        """Extract stock tickers from text"""
        return self.ticker_pattern.findall(text)

    def clean(self, text: str) -> str:
        """Complete cleaning pipeline"""
        text = text.lower()
        text = self.remove_urls(text)
        text = self.remove_special_chars(text)
        text = self.normalize_whitespace(text)
        return text.strip()
