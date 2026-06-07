"""Financial Text Expander Module - Expand abbreviations and extract metrics"""
import re
from typing import Dict, List, Tuple


class FinancialTextExpander:
    """Expand financial abbreviations and handle domain jargon"""

    def __init__(self):
        self.abbreviations = {
            'eps': 'earnings per share',
            'p/e': 'price to earnings',
            'yoy': 'year over year',
            'qoq': 'quarter over quarter',
            'ipo': 'initial public offering',
            'ma': 'mergers and acquisitions',
            'ebitda': 'earnings before interest taxes depreciation amortization',
            'fcf': 'free cash flow',
            'roi': 'return on investment',
            'etf': 'exchange traded fund',
            'ath': 'all time high',
            'atl': 'all time low',
            'btd': 'buy the dip',
            'fomo': 'fear of missing out',
            'hodl': 'hold on for dear life'
        }
        self.number_patterns = {
            'percentage': re.compile(r'(\d+\.?\d*)\%'),
            'currency': re.compile(r'\$(\d+\.?\d*)(B|M|K)?'),
            'ratio': re.compile(r"(\d+\.?\d*):(\d+\.?\d*)")
        }

    def expand_abbreviations(self, text: str) -> str:
        """Expand common financial abbreviations"""
        for abbr, full in self.abbreviations.items():
            pattern = re.compile(r'\b' + abbr + r'\b', re.IGNORECASE)
            text = pattern.sub(full, text)
        return text

    def normalize_numbers(self, text: str) -> str:
        """Normalize numerical expressions"""
        def convert_suffix(match):
            number = float(match.group(1))
            suffix = match.group(2)
            if suffix == 'B':
                return f"${number * 1e9:.0f}"
            elif suffix == 'M':
                return f"${number * 1e6:.0f}"
            elif suffix == 'K':
                return f"${number * 1e3:.0f}"
            return match.group(0)
        return self.number_patterns['currency'].sub(convert_suffix, text)

    def extract_metrics(self, text: str) -> Dict[str, List[float]]:
        """Extract numerical metrics from text"""
        metrics = {'percentages': [], 'amounts': [], 'ratios': []}
        for match in self.number_patterns['percentage'].finditer(text):
            metrics['percentages'].append(float(match.group(1)))
        for match in self.number_patterns['currency'].finditer(text):
            metrics['amounts'].append(float(match.group(1)))
        for match in self.number_patterns['ratio'].finditer(text):
            metrics['ratios'].append(
                (float(match.group(1)), float(match.group(2))))
        return metrics
