"""Comprehensive Preprocessor Module - End-to-end preprocessing pipeline"""
from typing import Dict, Optional
from datetime import datetime
from preprocessing.text_cleaner import TextCleaner
from preprocessing.tokenizer import FinancialTokenizer
from preprocessing.text_normalizer import TextNormalizer
from preprocessing.financial_ner import FinancialNER
from preprocessing.text_expander import FinancialTextExpander


class ComprehensivePreprocessor:
    """End-to-end preprocessing pipeline for financial news"""

    def __init__(self):
        self.cleaner = TextCleaner()
        self.tokenizer = FinancialTokenizer(use_transformer=False)
        self.normalizer = TextNormalizer(remove_stopwords=False)
        self.ner = FinancialNER()
        self.expander = FinancialTextExpander()

    def preprocess(self, text: str, timestamp: Optional[datetime] = None, include_entities: bool = True) -> Dict:
        start_time = datetime.now()
        result = {
            'original': text,
            'timestamp': timestamp or datetime.now(),
            'cleaned': None,
            'tokens': None,
            'entities': None,
            'tickers': None,
            'metrics': None,
            'processing_time': None
        }
        result['tickers'] = self.cleaner.extract_tickers(text)
        result['cleaned'] = self.cleaner.clean(text)
        expanded = self.expander.expand_abbreviations(result['cleaned'])
        result['tokens'] = self.tokenizer.word_tokenize(expanded)
        if include_entities:
            result['entities'] = self.ner.extract_entities(text)
        result['metrics'] = self.expander.extract_metrics(text)
        result['processing_time'] = (
            datetime.now() - start_time).total_seconds()
        return result

    def batch_preprocess(self, texts: list) -> list:
        return [self.preprocess(text) for text in texts]
