"""
Main Application Module - Sentiment Analysis System
Orchestrator only (NO API HERE)

Features:
- Multi-component sentiment analysis (lexicon + transformer ensemble)
- Financial text preprocessing with NER
- Real-time streaming support via Kafka
- Feature engineering for ML models
- Backtesting capabilities
"""

import logging
from typing import Optional, List, Dict, Any
from datetime import datetime

from preprocessing import (
    ComprehensivePreprocessor, TextCleaner, FinancialTokenizer,
    TextNormalizer, FinancialNER, FinancialTextExpander, TextVectorizer
)
from models import (
    LexiconSentimentAnalyzer, MLSentimentClassifier,
    TransformerSentimentAnalyzer, EnsembleSentimentAnalyzer
)
from data import (
    NewsDataCollector, SocialMediaCollector, SentimentDataManager
)
from realtime import (
    SentimentKafkaManager, NewsStreamProducer, SentimentStreamProcessor,
    RealtimeSignalGenerator, SignalAggregatorConsumer
)
from utils import (
    SentimentFeatureEngineer, SentimentBacktester,
    SpamClassifier, InfluenceScorer, SocialSignalAggregator
)

logger = logging.getLogger(__name__)


class SentimentAnalysisSystem:
    """Main sentiment analysis orchestrator (CORE ENGINE)

    Manages text preprocessing, sentiment analysis, feature engineering,
    and provides batch processing capabilities.
    """

    def __init__(self, config: dict = None, enable_logging: bool = False):
        """Initialize system components.

        Args:
            config: Configuration dict (optional)
            enable_logging: Enable debug logging (default: False)
        """
        self.config = config or {}
        self._init_time = datetime.now()

        if enable_logging:
            logging.basicConfig(level=logging.DEBUG)
            logger.debug("System initialized with debug logging")

        # PREPROCESSING
        self.preprocessor = ComprehensivePreprocessor()

        # MODELS
        self.lexicon_analyzer = LexiconSentimentAnalyzer()
        self.ml_classifier = MLSentimentClassifier()
        self.transformer = TransformerSentimentAnalyzer()

        self.ensemble_analyzer = EnsembleSentimentAnalyzer(
            self.lexicon_analyzer,
            self.transformer
        )

        # DATA + UTILS
        self.data_manager = SentimentDataManager()
        self.feature_engineer = SentimentFeatureEngineer()
        self.backtester = SentimentBacktester()

        logger.info("System initialized successfully")

    def analyze_text(self, text: str, ticker: str = None) -> dict:
        """Analyze sentiment of a single text.

        Args:
            text: Input text to analyze
            ticker: Optional stock ticker symbol

        Returns:
            Dict with preprocessed text, sentiment, and features
        """
        if not isinstance(text, str):
            logger.warning(f"Input text is not string: {type(text)}")
            text = str(text)

        try:
            preprocessed = self.preprocessor.preprocess(text)
            sentiment = self.ensemble_analyzer.analyze(text)

            features_df = self.feature_engineer.build({
                "text": text,
                "sentiment": sentiment,
                "ticker": ticker
            })

            features = features_df.to_dict(orient="records")[0]

            result = {
                "preprocessed": preprocessed,
                "sentiment": sentiment,
                "features": features
            }
            logger.debug(f"Text analyzed successfully (ticker: {ticker})")
            return result

        except Exception as e:
            logger.error(f"Error analyzing text: {str(e)}")
            raise

    def batch_analyze_texts(self, texts: list, show_progress: bool = False) -> list:
        """Analyze sentiment of multiple texts.

        Args:
            texts: List of text strings to analyze
            show_progress: Print progress updates (default: False)

        Returns:
            List of analysis results
        """
        if not isinstance(texts, list):
            logger.error(f"Input must be list, got {type(texts)}")
            return []

        if len(texts) == 0:
            logger.debug("Empty text list provided")
            return []

        results = []
        for i, text in enumerate(texts):
            if show_progress and len(texts) > 1:
                progress = (i + 1) / len(texts) * 100
                print(f"Progress: {progress:.1f}% ({i+1}/{len(texts)})")

            results.append(self.analyze_text(text))

        logger.info(f"Batch analysis complete: {len(texts)} texts processed")
        return results

    def get_system_info(self) -> dict:
        """Get system status and component information.

        Returns:
            Dict with system status and component details
        """
        uptime = (datetime.now() - self._init_time).total_seconds()
        return {
            "status": "ready",
            "uptime_seconds": uptime,
            "components": {
                "preprocessor": self.preprocessor.__class__.__name__,
                "lexicon_analyzer": self.lexicon_analyzer.__class__.__name__,
                "ml_classifier": self.ml_classifier.__class__.__name__,
                "transformer": self.transformer.__class__.__name__,
                "ensemble_analyzer": self.ensemble_analyzer.__class__.__name__
            },
            "config": self.config
        }

    # =========================
    # CLEANUP
    # =========================
    def close(self):
        """Clean up resources and close connections."""
        try:
            self.data_manager.close()
            logger.info("System closed successfully")
        except Exception as e:
            logger.error(f"Error closing system: {str(e)}")
            raise


# =========================
# CLI ENTRY (NO API HERE)
# =========================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    system = SentimentAnalysisSystem(enable_logging=True)

    print("\n" + "=" * 60)
    print("SENTIMENT ANALYSIS SYSTEM - CORE ENGINE")
    print("=" * 60)

    print("\n[1/3] System Status:")
    info = system.get_system_info()
    print(f"Status: {info['status']}")
    print(f"Components initialized: {len(info['components'])}")

    print("\n[2/3] Single Text Analysis Sample:")
    sample = system.analyze_text("Apple stock is going to moon 🚀")
    print(f"Input: Apple stock is going to moon 🚀")
    print(f"Sentiment: {sample['sentiment'].get('ensemble_sentiment', 'N/A')}")
    print(f"Score: {sample['sentiment'].get('ensemble_score', 'N/A'):.3f}")

    print("\n[3/3] Batch Analysis Sample:")
    batch_texts = [
        "Stock surged 15% today",
        "Market crashed badly",
        "Company holds meeting"
    ]
    batch_results = system.batch_analyze_texts(batch_texts)
    for i, result in enumerate(batch_results, 1):
        print(f"  {i}. {batch_texts[i-1][:30]}... → "
              f"{result['sentiment'].get('ensemble_sentiment', 'N/A')}")

    print("\n" + "=" * 60)
    print("System ready for analysis!")
    print("=" * 60 + "\n")

    system.close()
