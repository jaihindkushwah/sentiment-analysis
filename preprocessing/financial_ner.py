"""Financial NER Module - Named Entity Recognition for financial texts"""
from typing import Dict, List
import spacy


class FinancialNER:
    """Named Entity Recognition for financial texts"""

    def __init__(self):
        self.nlp = spacy.load('en_core_web_sm')
        self.financial_keywords = {
            'METRIC': ['revenue', 'earnings', 'ebitda', 'profit', 'margin', 'eps'],
            'ACTION': ['buy', 'sell', 'upgrade', 'downgrade', 'beat', 'miss'],
            'SENTIMENT': ['surge', 'plunge', 'rally', 'crash', 'soar', 'tumble']
        }

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities from text"""
        doc = self.nlp(text)
        entities = {
            'ORG': [],
            'PERSON': [],
            'GPE': [],
            'MONEY': [],
            'PERCENT': [],
            'DATE': []
        }
        for ent in doc.ents:
            if ent.label_ in entities:
                entities[ent.label_].append(ent.text)
        return entities

    def extract_financial_terms(self, text: str) -> Dict[str, List[str]]:
        """Extract domain-specific financial terms"""
        text_lower = text.lower()
        results = {}
        for category, keywords in self.financial_keywords.items():
            results[category] = [kw for kw in keywords if kw in text_lower]
        return results

    def extract_context(self, text: str, entity: str, window: int = 5) -> str:
        """Extract context around a named entity"""
        doc = self.nlp(text)
        for ent in doc.ents:
            if ent.text.lower() == entity.lower():
                start = max(0, ent.start - window)
                end = min(len(doc), ent.end + window)
                return doc[start:end].text
        return ""
