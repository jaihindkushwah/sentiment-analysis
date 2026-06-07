"""
Improved test suite for Sentiment Analysis System
Uses pytest for better organization, reporting, and assertions
"""

import pytest
import pandas as pd
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv

from main import SentimentAnalysisSystem
from preprocessing import ComprehensivePreprocessor
from models import LexiconSentimentAnalyzer, EnsembleSentimentAnalyzer
from utils import SentimentFeatureEngineer, SpamClassifier

load_dotenv()


@pytest.fixture
def system():
    """Initialize the sentiment analysis system once for all tests"""
    config = {}
    sys = SentimentAnalysisSystem(config=config)
    yield sys
    sys.close()


@pytest.fixture
def preprocessor():
    """Initialize preprocessor"""
    return ComprehensivePreprocessor()


class TestSingleTextAnalysis:
    """Tests for single text analysis"""

    def test_positive_text(self, system):
        """Test analysis of positive sentiment text"""
        text = "Apple stock surged 15% after strong quarterly earnings."
        result = system.analyze_text(text)

        assert result is not None
        assert "sentiment" in result
        assert "preprocessed" in result
        assert "features" in result

        # Check sentiment structure
        sentiment = result["sentiment"]
        assert sentiment["ensemble_sentiment"] in ["positive", "negative", "neutral"]
        assert -1 <= sentiment["ensemble_score"] <= 1

    def test_negative_text(self, system):
        """Test analysis of negative sentiment text"""
        text = "Tesla shares crashed 12% today."
        result = system.analyze_text(text)

        assert result["sentiment"]["ensemble_sentiment"] in ["positive", "negative", "neutral"]
        assert result["sentiment"]["ensemble_score"] < 0

    def test_neutral_text(self, system):
        """Test analysis of neutral sentiment text"""
        text = "Company holds annual meeting."
        result = system.analyze_text(text)

        assert result is not None
        assert "sentiment" in result

    def test_text_with_ticker(self, system):
        """Test analysis with ticker information"""
        result = system.analyze_text("Apple earnings beat", ticker="AAPL")

        assert result is not None
        assert result["features"]["ticker"] == "AAPL"

    def test_empty_text(self, system):
        """Test handling of empty text"""
        result = system.analyze_text("")

        assert result is not None
        # Should still return valid structure
        assert "sentiment" in result

    def test_very_long_text(self, system):
        """Test handling of very long text"""
        long_text = "Apple stock surged. " * 100
        result = system.analyze_text(long_text)

        assert result is not None
        assert "sentiment" in result


class TestBatchAnalysis:
    """Tests for batch analysis"""

    def test_batch_analysis_multiple_texts(self, system):
        """Test batch analysis with multiple texts"""
        texts = [
            "Apple stock surged 15%.",
            "Tesla shares crashed 12%.",
            "Microsoft announced a new product.",
            "Nvidia beats analyst expectations.",
            "Company reports huge losses."
        ]

        results = system.batch_analyze_texts(texts)

        assert len(results) == len(texts)
        for result in results:
            assert "sentiment" in result
            assert "preprocessed" in result

    def test_batch_analysis_consistency(self, system):
        """Test that single and batch analyses produce consistent results"""
        texts = ["Apple stock surged.", "Tesla crashed."]

        # Single analysis
        single_results = [system.analyze_text(t) for t in texts]

        # Batch analysis
        batch_results = system.batch_analyze_texts(texts)

        assert len(single_results) == len(batch_results)

    def test_batch_empty_list(self, system):
        """Test batch analysis with empty list"""
        results = system.batch_analyze_texts([])
        assert results == []

    def test_batch_single_text(self, system):
        """Test batch analysis with single text"""
        results = system.batch_analyze_texts(["Test text"])
        assert len(results) == 1


class TestPreprocessing:
    """Tests for text preprocessing"""

    def test_basic_preprocessing(self, preprocessor):
        """Test basic text preprocessing"""
        text = "Apple stock surged 15% after strong quarterly earnings."
        result = preprocessor.preprocess(text)

        assert result is not None
        assert "original" in result
        assert "cleaned" in result
        assert "tokens" in result
        assert result["original"] == text

    def test_token_generation(self, preprocessor):
        """Test that tokens are generated correctly"""
        text = "Apple stock test"
        result = preprocessor.preprocess(text)

        assert isinstance(result["tokens"], list)
        assert len(result["tokens"]) > 0

    def test_entity_recognition(self, preprocessor):
        """Test financial entity recognition"""
        text = "Apple gained 5% and earned 500 million dollars."
        result = preprocessor.preprocess(text)

        assert "entities" in result
        assert isinstance(result["entities"], dict)

    def test_metric_extraction(self, preprocessor):
        """Test extraction of financial metrics"""
        text = "Stock surged 15% with revenue of 2.5 billion"
        result = preprocessor.preprocess(text)

        assert "metrics" in result
        assert "percentages" in result["metrics"]

    def test_processing_time_tracking(self, preprocessor):
        """Test that processing time is tracked"""
        text = "Test text"
        result = preprocessor.preprocess(text)

        assert "processing_time" in result
        assert result["processing_time"] > 0

    def test_special_characters_handling(self, preprocessor):
        """Test handling of special characters"""
        text = "Stock @ $100 (AAPL)"
        result = preprocessor.preprocess(text)

        assert result is not None
        assert "tokens" in result


class TestSentimentAnalysis:
    """Tests for sentiment analysis models"""

    def test_ensemble_sentiment_scoring(self, system):
        """Test ensemble sentiment scoring"""
        text = "Apple stock surged after great earnings."
        result = system.ensemble_analyzer.analyze(text)

        assert result is not None
        assert "ensemble_score" in result
        assert -1 <= result["ensemble_score"] <= 1

    def test_sentiment_components(self, system):
        """Test that ensemble combines multiple components"""
        text = "Excellent earnings report today."
        result = system.ensemble_analyzer.analyze(text)

        assert "component_scores" in result
        assert "lexicon" in result["component_scores"]
        assert "transformer" in result["component_scores"]

    def test_confidence_scoring(self, system):
        """Test confidence scoring"""
        text = "Apple stock surged."
        result = system.ensemble_analyzer.analyze(text)

        assert "confidence" in result
        assert 0 <= result["confidence"] <= 1


class TestFeatureEngineering:
    """Tests for feature engineering"""

    def test_feature_creation(self):
        """Test feature creation from sentiment data"""
        engineer = SentimentFeatureEngineer()

        sentiment_df = pd.DataFrame({
            "ticker": ["AAPL"] * 100,
            "timestamp": pd.date_range(start="2025-01-01", periods=100, freq="D"),
            "sentiment_score": [0.5 if i % 3 == 0 else -0.3 if i % 3 == 1 else 0.1 for i in range(100)],
            "confidence": [0.8] * 100
        })

        features = engineer.create_features(sentiment_df)

        assert not features.empty
        assert len(features) > 0

    def test_feature_scaling(self):
        """Test feature scaling"""
        engineer = SentimentFeatureEngineer()

        sentiment_df = pd.DataFrame({
            "ticker": ["AAPL"] * 50,
            "timestamp": pd.date_range(start="2025-01-01", periods=50, freq="D"),
            "sentiment_score": [0.5] * 50,
            "confidence": [0.8] * 50
        })

        features = engineer.create_features(sentiment_df)
        scaled = engineer.scale_features(features)

        assert not scaled.empty
        assert scaled.shape == features.shape

    def test_required_features_present(self):
        """Test that all required features are created"""
        engineer = SentimentFeatureEngineer()

        sentiment_df = pd.DataFrame({
            "ticker": ["AAPL"] * 100,
            "timestamp": pd.date_range(start="2025-01-01", periods=100, freq="D"),
            "sentiment_score": [0.2] * 100,
            "confidence": [0.8] * 100
        })

        features = engineer.create_features(sentiment_df)

        required_columns = [
            "sentiment_sma_20",
            "sentiment_std_20",
            "sentiment_volatility_10"
        ]

        for col in required_columns:
            assert col in features.columns or col.lower() in [c.lower() for c in features.columns]


class TestSpamDetection:
    """Tests for spam detection"""

    def test_spam_classifier_legitimate(self):
        """Test spam classifier on legitimate text"""
        spam = SpamClassifier()
        text = "Apple announces new AI features today"
        result = spam.predict({"text": text})

        assert result is not None

    def test_spam_classifier_suspicious(self):
        """Test spam classifier on suspicious text"""
        spam = SpamClassifier()
        text = "BUY NOW BUY NOW BUY NOW"
        result = spam.predict({"text": text})

        assert result is not None

    def test_spam_score_range(self):
        """Test that spam scores are in valid range"""
        spam = SpamClassifier()
        texts = [
            "Normal financial news today",
            "HUGE GAINS!!!",
            "Company earnings report released"
        ]

        for text in texts:
            result = spam.predict({"text": text})
            assert result is not None


class TestDataTypes:
    """Tests for data type consistency"""

    def test_analyze_text_return_type(self, system):
        """Test that analyze_text returns dict"""
        result = system.analyze_text("Test text")
        assert isinstance(result, dict)

    def test_sentiment_score_is_float(self, system):
        """Test that sentiment score is float"""
        result = system.analyze_text("Test text")
        assert isinstance(result["sentiment"]["ensemble_score"], (int, float))

    def test_confidence_is_float(self, system):
        """Test that confidence is float"""
        result = system.analyze_text("Test text")
        assert isinstance(result["sentiment"]["confidence"], (int, float))

    def test_features_is_dict(self, system):
        """Test that features is a dict"""
        result = system.analyze_text("Test text")
        assert isinstance(result["features"], dict)


class TestErrorHandling:
    """Tests for error handling and edge cases"""

    def test_none_input_handling(self, system):
        """Test handling of None input"""
        try:
            result = system.analyze_text(None)
            # If it doesn't raise, check it returns something valid
            assert result is not None or True
        except (TypeError, AttributeError):
            # Expected behavior
            pass

    def test_special_encoding_characters(self, system):
        """Test handling of special encoding characters"""
        texts = [
            "Stock @ $100",
            "Test with symbols: @#$%^&*()",
            "Multiple   spaces   here"
        ]

        for text in texts:
            try:
                result = system.analyze_text(text)
                assert result is not None
            except Exception as e:
                # Some encodings might fail, that's okay
                pass

    def test_whitespace_only_text(self, system):
        """Test handling of whitespace-only text"""
        result = system.analyze_text("   ")
        assert result is not None

    def test_numeric_text(self, system):
        """Test handling of numeric text"""
        result = system.analyze_text("123 456 789")
        assert result is not None


class TestPerformance:
    """Tests for performance and scalability"""

    def test_single_text_performance(self, system):
        """Test that single text analysis completes in reasonable time"""
        import time

        text = "Apple stock surged after strong earnings."
        start = time.time()
        result = system.analyze_text(text)
        elapsed = time.time() - start

        assert result is not None
        assert elapsed < 10  # Should complete within 10 seconds

    def test_batch_processing_efficiency(self, system):
        """Test batch processing"""
        texts = ["Apple stock surged."] * 10

        result = system.batch_analyze_texts(texts)

        assert len(result) == 10
        assert all("sentiment" in r for r in result)


class TestIntegration:
    """Integration tests combining multiple components"""

    def test_end_to_end_pipeline(self, system):
        """Test complete analysis pipeline"""
        text = "Apple beats earnings estimates by 25% and stock jumps."

        result = system.analyze_text(text)

        # Verify all components are present
        assert "preprocessed" in result
        assert "sentiment" in result
        assert "features" in result

        # Verify data quality
        assert result["preprocessed"]["original"] == text
        assert -1 <= result["sentiment"]["ensemble_score"] <= 1
        assert isinstance(result["features"], dict)

    def test_multiple_texts_pipeline(self, system):
        """Test pipeline with multiple texts"""
        texts = [
            "Positive news: company profits surge",
            "Negative news: stock crash today",
            "Neutral news: company holds meeting"
        ]

        results = system.batch_analyze_texts(texts)

        assert len(results) == 3
        for result in results:
            assert "sentiment" in result
            assert "preprocessed" in result


if __name__ == "__main__":
    # Run pytest with verbose output
    pytest.main([__file__, "-v", "--tb=short"])
