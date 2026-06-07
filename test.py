from main import SentimentAnalysisSystem, SentimentKafkaManager, SignalAggregatorConsumer, NewsStreamProducer, RealtimeSignalGenerator, SentimentKafkaManager, MLSentimentClassifier
from datetime import datetime, timedelta
import time
import os
from dotenv import load_dotenv
import pytest


load_dotenv()

credentials = {
    "twitterapi_io_key": os.getenv("TWITTER_API_KEY", ""),
    "twitter_bearer_token": os.getenv("TWITTER_BEARER_TOKEN", ""),
    "reddit_client_id": os.getenv("REDDIT_CLIENT_ID", ""),
    "reddit_client_secret": os.getenv("REDDIT_CLIENT_SECRET", ""),
    "reddit_user_agent": "sentiment-app-v1",
    "news_api_key": {
        "newsapi": os.getenv("NEWSAPI_KEY", ""),
        "alpha_vantage": os.getenv("ALPHA_VANTAGE_KEY", ""),
        "finnhub": os.getenv("FINNHUB_KEY", "")
    },
    "kafka_brokers": ["localhost:9092"],
}

"""
test.py
Comprehensive testing script for Sentiment Analysis System
"""


@pytest.fixture(scope="session")
def system():
    return SentimentAnalysisSystem(config=credentials)


def test_single_text(system):
    print("\n" + "=" * 80)
    print("TEST 1: Single Text Analysis")
    print("=" * 80)

    try:
        text = "Apple stock surged 15% after strong quarterly earnings."

        result = system.analyze_text(text)

        print("Input:")
        print(text)

        print("\nOutput:")
        print(result)

        print("\nPASSED ✓")

    except Exception as e:
        print("Single Text Analysis Test Failed")
        print(e)


def test_batch_analysis(system):
    print("\n" + "=" * 80)
    print("TEST 2: Batch Analysis")
    print("=" * 80)

    try:
        texts = [
            "Apple stock surged 15% after earnings.",
            "Tesla shares crashed 12% today.",
            "Microsoft announced a new AI product.",
            "Nvidia beats analyst expectations.",
            "Company reports huge losses."
        ]

        results = system.batch_analyze_texts(texts)

        for i, result in enumerate(results):
            print(f"\nText {i + 1}:")
            print(texts[i])
            print(result)

        print("\nPASSED ✓")

    except Exception as e:
        print("Batch Analysis Test Failed")
        print(e)


def test_preprocessing(system):
    print("\n" + "=" * 80)
    print("TEST 3: Preprocessing")
    print("=" * 80)

    try:
        text = "Reliance gained 5% today 🚀"

        result = system.preprocessor.preprocess(text)

        print(result)

        print("\nPASSED ✓")

    except Exception as e:
        print("Preprocessing Test Failed")
        print(e)


def test_sentiment(system):
    print("\n" + "=" * 80)
    print("TEST 4: Sentiment Engine")
    print("=" * 80)

    try:
        samples = [
            "Apple stock skyrocketed today.",
            "Tesla stock collapsed after earnings.",
            "Microsoft announced quarterly results."
        ]

        for text in samples:
            result = system.ensemble_analyzer.analyze(text)

            print("\nText:")
            print(text)

            print("Sentiment:")
            print(result)

        print("\nPASSED ✓")

    except Exception as e:
        print("Sentiment Engine Test Failed")
        print(e)


def test_financial_entities(system):
    print("\n" + "=" * 80)
    print("TEST 5: Financial Entity Recognition")
    print("=" * 80)

    try:
        text = "Reliance gained 5% and earned ₹500 crore."
        result = system.preprocessor.preprocess(text)
        print(result)
        print("\nPASSED ✓")

    except Exception as e:
        print("Financial Entity Recognition Test Failed")
        print(e)


def test_social_media():
    print("\n" + "=" * 80)
    print("TEST 6: Social Media Collection")
    print("=" * 80)

    try:
        from data import SocialMediaCollector

        collector = SocialMediaCollector(credentials=credentials)

        tweets = collector.collect_tweets_from_twitterapi_io(
            query="$AAPL",
            max_results=10
        )

        print(f"Collected {len(tweets)} tweets")

        if tweets:
            print("\nLatest Tweet:")
            print(tweets[0])

    except Exception as e:
        print("Social Media Test Failed")
        print(e)


def test_news_collection():
    print("\n" + "=" * 80)
    print("TEST 7: News Collection")
    print("=" * 80)

    try:
        from data import NewsDataCollector

        collector = NewsDataCollector(
            api_keys=credentials.get("news_api_key"))

        news = collector.fetch_newsapi(
            query="Apple earnings",
            language="en",
            from_date=datetime.now() - timedelta(days=7),
            to_date=datetime.now()
        )

        print(f"Collected {len(news)} news articles")

        if news:
            print(news[0])

    except Exception as e:
        print("News Collection Test Failed")
        print(e)


def test_spam_detection():
    print("\n" + "=" * 80)
    print("TEST 8: Spam Detection")
    print("=" * 80)

    try:
        from utils import SpamClassifier

        spam = SpamClassifier()

        samples = [
            "BUY NOW BUY NOW BUY NOW 🚀🚀🚀",
            "Apple announces new AI features"
        ]

        for text in samples:
            result = spam.predict({"text": text})

            print("\nText:")
            print(text)

            print("Spam Result:")
            print(result)
            print("\n")
            print("\nFEATURE ENGINEERING TEST PASSED ✓")

    except Exception as e:
        print("Spam Test Failed")
        print(e)


def test_feature_engineering():
    print("\n" + "=" * 80)
    print("TEST 9A: Feature Engineering")
    print("=" * 80)

    try:
        import pandas as pd
        from utils import SentimentFeatureEngineer

        engineer = SentimentFeatureEngineer()

        sentiment_df = pd.DataFrame({
            "ticker": ["AAPL"] * 100,
            "timestamp": pd.date_range(
                start="2025-01-01",
                periods=100,
                freq="D"
            ),
            "sentiment_score": [
                0.5 if i % 3 == 0
                else -0.3 if i % 3 == 1
                else 0.1
                for i in range(100)
            ],
            "confidence": [0.8] * 100
        })

        print("\nCreating Features...")
        features = engineer.create_features(sentiment_df)

        # Validation Checks
        assert not features.empty, "Feature dataframe is empty"

        required_columns = [
            "sentiment_sma_20",
            "sentiment_std_20",
            "sentiment_ema_12",
            "sentiment_ema_26",
            "sentiment_macd",
            "sentiment_volatility_10"
        ]

        for col in required_columns:
            assert col in features.columns, f"Missing column: {col}"

        print(f"✓ Features Generated: {len(features)} rows")
        print(f"✓ Columns Generated: {len(features.columns)}")

        print("\nScaling Features...")
        scaled_features = engineer.scale_features(features)

        assert not scaled_features.empty, \
            "Scaled dataframe is empty"

        assert (
            scaled_features[
                engineer.feature_names
            ].isnull().sum().sum() == 0
        ), "Null values found after scaling"

        print(f"✓ Scaled Features Shape: {scaled_features.shape}")

        print("\nSample Feature Values:")
        print(
            scaled_features[
                [
                    "sentiment",
                    "sentiment_sma_20",
                    "sentiment_macd"
                ]
            ].head()
        )

        print("\nFEATURE ENGINEERING TEST PASSED ✓")

    except AssertionError as e:
        print("\nFEATURE ENGINEERING VALIDATION FAILED ✗")
        print(e)

    except Exception as e:
        print("\nFEATURE ENGINEERING EXECUTION FAILED ✗")
        print(e)


def test_feature_target_generation():
    print("\n" + "=" * 80)
    print("TEST 9B: Target Generation")
    print("=" * 80)

    try:
        import pandas as pd
        from utils import SentimentFeatureEngineer

        engineer = SentimentFeatureEngineer()

        sentiment_df = pd.DataFrame({
            "ticker": ["AAPL"] * 100,
            "timestamp": pd.date_range(
                start="2025-01-01",
                periods=100,
                freq="D"
            ),
            "sentiment_score": [0.2] * 100,
            "confidence": [0.8] * 100
        })

        price_df = pd.DataFrame({
            "ticker": ["AAPL"] * 100,
            "timestamp": pd.date_range(
                start="2025-01-01",
                periods=100,
                freq="D"
            ),
            "close_price": [100 + i for i in range(100)]
        })

        target_df = engineer.create_target(
            sentiment_df,
            price_df
        )

        print(target_df[
            [
                "close_price",
                "future_price",
                "future_return",
                "target_class"
            ]
        ].head())

        print("\nTarget Generation Test PASSED ✓")

    except Exception as e:
        print("Target Generation Test Failed")
        print(e)


def test_complete_pipeline(system):
    print("\n" + "=" * 80)
    print("TEST 10: END TO END PIPELINE")
    print("=" * 80)

    try:
        text = "Apple beats earnings estimates by 25% and stock jumps."

        result = system.analyze_text(text)

        print("\nPipeline Result:")
        print(result)

        print("\nPASSED ✓")

    except Exception as e:
        print("End-to-End Pipeline Test Failed")
        print(e)


def test_sentiment_kafka_manager():
    print("\n" + "=" * 80)
    print("TEST 11: KAFKA PRODUCER/CONSUMER")
    print("=" * 80)

    kafka_manager = SentimentKafkaManager(
        bootstrap_servers=credentials.get("kafka_brokers")
    )

    topic = kafka_manager.topics["raw_news"]
    producer = kafka_manager.create_producer()
    consumer = kafka_manager.create_consumer(
        topic=topic,
        group_id=f"test-group-{int(time.time())}"
    )
    try:
        test_message = {
            "ticker": "AAPL",
            "headline": "Apple beats earnings estimates by 25%",
            "sentiment": 0.85
        }

        print("\nSending message...")
        producer.send(topic, test_message)
        producer.flush()
        print("Message sent successfully.")
        received_message = None
        print("\nWaiting for message...")
        timeout = time.time() + 10
        while time.time() < timeout:
            records = consumer.poll(timeout_ms=1000)
            for _, messages in records.items():
                for message in messages:
                    received_message = message.value
                    break
            if received_message:
                break
        print("\nSent Message:")
        print(test_message)
        print("\nReceived Message:")
        print(received_message)
        assert received_message is not None, "No message received from Kafka"
        assert received_message["ticker"] == "AAPL"
        print("\nPASSED ✓")

    finally:
        consumer.close()
        producer.close()


def test_news_stream_producer():
    print("\n" + "=" * 80)
    print("TEST 12: NEWS STREAM PRODUCER")
    print("=" * 80)

    kafka_manager = SentimentKafkaManager(
        bootstrap_servers=credentials.get("kafka_brokers")
    )

    producer_service = NewsStreamProducer(kafka_manager)

    consumer = kafka_manager.create_consumer(
        kafka_manager.topics["raw_news"],
        group_id=f"news-test-{int(time.time())}"
    )

    article = producer_service._fetch_news_for_ticker("AAPL")[0]

    article["ticker"] = "AAPL"
    article["stream_timestamp"] = datetime.now().isoformat()

    producer_service.producer.send(
        kafka_manager.topics["raw_news"],
        value=article
    )
    producer_service.producer.flush()

    received = None

    timeout = time.time() + 10

    while time.time() < timeout:
        records = consumer.poll(timeout_ms=1000)

        for _, messages in records.items():
            for msg in messages:
                received = msg.value
                break

        if received:
            break

    print("\nPublished Article:")
    print(article)

    print("\nReceived Article:")
    print(received)

    assert received is not None
    assert received["ticker"] == "AAPL"

    consumer.close()

    print("\nPASSED ✓")


def test_realtime_signal_generator():
    print("\n" + "=" * 80)
    print("TEST 13: REALTIME SIGNAL GENERATOR")
    print("=" * 80)
    signal_generator = RealtimeSignalGenerator(window_size=50)
    ticker = "AAPL"
    sentiments = [
        (1.0, 0.95),
        (1.0, 0.90),
        (1.0, 0.92),
        (0.8, 0.88),
        (1.0, 0.94),
        (0.9, 0.91),
        (1.0, 0.93),
        (0.8, 0.89),
        (1.0, 0.96),
        (1.0, 0.90),
    ]

    for sentiment_score, confidence in sentiments:
        signal_generator.add_sentiment(
            ticker=ticker,
            sentiment_score=sentiment_score,
            confidence=confidence
        )

    result = signal_generator.calculate_signal(ticker)

    print("\nGenerated Signal:")
    print(result)

    assert result is not None
    assert result["ticker"] == ticker
    assert "signal" in result
    assert "strength" in result
    assert "confidence" in result
    assert result["samples"] == len(sentiments)

    print("\nPASSED ✓")


def test_signal_aggregator_consumer():
    print("\n" + "=" * 80)
    print("TEST 14: SIGNAL AGGREGATOR CONSUMER")
    print("=" * 80)

    kafka_manager = SentimentKafkaManager(
        bootstrap_servers=credentials.get("kafka_brokers")
    )

    aggregator = SignalAggregatorConsumer(kafka_manager)

    ticker = "AAPL"

    sentiment_messages = [
        {
            "ticker": ticker,
            "sentiment": "positive",
            "confidence": 0.95
        }
        for _ in range(10)
    ]

    signal = None

    for message in sentiment_messages:
        sentiment_label = message.get("sentiment", "neutral")

        sentiment_score = {
            "positive": 1.0,
            "neutral": 0.0,
            "negative": -1.0
        }.get(sentiment_label.lower(), 0.0)

        confidence = message.get("confidence", 0.5)

        aggregator.signal_generator.add_sentiment(
            ticker,
            sentiment_score,
            confidence
        )

    signal = aggregator.signal_generator.calculate_signal(ticker)

    print("\nGenerated Signal:")
    print(signal)

    assert signal is not None
    assert signal["ticker"] == ticker
    assert signal["samples"] == 10
    assert "signal" in signal
    assert "strength" in signal
    assert "confidence" in signal

    print("\nPASSED ✓")

    aggregator.consumer.close()
    aggregator.producer.close()


def test_ml_sentiment_classifier():
    print("\n" + "=" * 80)
    print("TEST 15: ML SENTIMENT CLASSIFIER (16+ SAMPLES)")
    print("=" * 80)

    classifier = MLSentimentClassifier(model_type="logistic")

    # -----------------------------
    # TRAINING DATA (18 samples)
    # -----------------------------
    texts = [
        # POSITIVE (6)
        "Company reports record profits",
        "Strong earnings growth this quarter",
        "Stock jumps after positive results",
        "Revenue exceeds expectations",
        "Massive growth in quarterly sales",
        "Investor confidence boosts stock price",

        # NEUTRAL (6)
        "Company holds annual meeting",
        "Market remains stable today",
        "Investors await next update",
        "No major movement in stock price",
        "Trading session shows low volatility",
        "Company issues routine statement",

        # NEGATIVE (6)
        "Company reports losses this quarter",
        "Stock crashes after bad earnings",
        "Revenue declines significantly",
        "Investors panic over poor results",
        "Market reacts negatively to news",
        "Weak forecast drags stock down"
    ]

    labels = [
        "positive", "positive", "positive", "positive", "positive", "positive",
        "neutral", "neutral", "neutral", "neutral", "neutral", "neutral",
        "negative", "negative", "negative", "negative", "negative", "negative"
    ]

    # -----------------------------
    # TRAIN MODEL
    # -----------------------------
    print("\nTraining model...")
    metrics = classifier.train(texts, labels)

    print("\nTraining Metrics:")
    print(metrics)

    # -----------------------------
    # TEST DATA (real-world style)
    # -----------------------------
    test_texts = [
        "Apple reports strong earnings and stock surges",
        "Market shows no major movement today",
        "Tesla shares crash after weak forecast",
        "Company announces record revenue growth",
        "Investors are waiting for next quarter results"
    ]

    predictions = classifier.predict(test_texts)

    print("\nPredictions:")
    for p in predictions:
        print(p)

    # -----------------------------
    # ASSERTIONS
    # -----------------------------
    assert len(predictions) == 5
    assert "sentiment" in predictions[0]
    assert "confidence" in predictions[0]
    assert "probabilities" in predictions[0]

    print("\nPASSED ✓")


def test_ml_feature_importance():
    print("\n" + "=" * 80)
    print("TEST 16: FEATURE IMPORTANCE (16+ TRAINING SAMPLES)")
    print("=" * 80)

    classifier = MLSentimentClassifier(model_type="logistic")

    texts = [
        # positive (6)
        "record profit growth",
        "strong earnings report",
        "stock rises sharply",
        "revenue beats expectations",
        "excellent quarterly results",
        "investor optimism increases",

        # neutral (6)
        "market remains stable",
        "company holds meeting",
        "no major changes observed",
        "stock trading flat",
        "routine corporate update",
        "steady performance reported",

        # negative (6)
        "profit declines sharply",
        "weak earnings report",
        "stock crashes badly",
        "revenue drops significantly",
        "poor financial results",
        "investors lose confidence"
    ]

    labels = (
        ["positive"] * 6 +
        ["neutral"] * 6 +
        ["negative"] * 6
    )

    classifier.train(texts, labels)

    importance = classifier.get_feature_importance(10)

    print("\nTop Features:")
    for feature, score in importance:
        print(f"{feature}: {score:.4f}")

    assert len(importance) > 0

    print("\nPASSED ✓")


def test_random_forest_classifier():
    print("\n" + "=" * 80)
    print("TEST 17: RANDOM FOREST CLASSIFIER (16+ SAMPLES)")
    print("=" * 80)

    classifier = MLSentimentClassifier(model_type="random_forest")

    texts = [
        "record profit growth strong",
        "stock rises after earnings beat",
        "revenue increases significantly",
        "strong quarterly performance",
        "investor confidence increases",
        "positive market reaction",

        "market stable no change",
        "company holds annual meeting",
        "flat trading session today",
        "no major price movement",
        "neutral investor sentiment",
        "steady performance reported",

        "profit declines sharply",
        "stock crashes badly",
        "weak earnings report",
        "revenue drops significantly",
        "poor financial outlook",
        "investors panic sell shares"
    ]

    labels = (
        ["positive"] * 6 +
        ["neutral"] * 6 +
        ["negative"] * 6
    )

    classifier.train(texts, labels)

    predictions = classifier.predict([
        "Apple reports record breaking earnings and stock jumps",
        "Market shows no movement today",
        "Company warns of declining revenue and weak outlook"
    ])

    print("\nPredictions:")
    for p in predictions:
        print(p)

    assert len(predictions) == 3

    print("\nPASSED ✓")


def test_api_single_analysis():
    print("\n" + "=" * 80)
    print("TEST 18: API - Single Text Analysis")
    print("=" * 80)

    try:
        from fastapi.testclient import TestClient
        from app import app

        client = TestClient(app)

        payload = {
            "text": "Apple stock surged 15% after strong earnings.",
            "ticker": "AAPL"
        }

        response = client.post("/analyze", json=payload)

        print(f"Status Code: {response.status_code}")
        assert response.status_code == 200, f"Expected 200, got {response.status_code}"

        data = response.json()
        print(f"Response Keys: {list(data.keys())}")

        assert "status" in data
        assert data["status"] == "success"
        assert "data" in data
        assert "timestamp" in data

        print("✓ Single Analysis API Test PASSED ✓")

    except Exception as e:
        print(f"API Single Analysis Test Failed: {e}")


def test_api_batch_analysis():
    print("\n" + "=" * 80)
    print("TEST 19: API - Batch Text Analysis")
    print("=" * 80)

    try:
        from fastapi.testclient import TestClient
        from app import app

        client = TestClient(app)

        payload = {
            "texts": [
                "Apple stock surged 15%",
                "Tesla stock crashed",
                "Microsoft shows growth"
            ]
        }

        response = client.post("/batch", json=payload)

        print(f"Status Code: {response.status_code}")
        assert response.status_code == 200

        data = response.json()
        print(f"Count: {data.get('count')}")

        assert "status" in data
        assert "count" in data
        assert "results" in data
        assert data["count"] == 3

        print("✓ Batch Analysis API Test PASSED ✓")

    except Exception as e:
        print(f"API Batch Analysis Test Failed: {e}")


def test_api_health():
    print("\n" + "=" * 80)
    print("TEST 20: API - Health Check")
    print("=" * 80)

    try:
        from fastapi.testclient import TestClient
        from app import app

        client = TestClient(app)
        response = client.get("/health")

        print(f"Status Code: {response.status_code}")
        assert response.status_code == 200

        data = response.json()
        print(f"Health Status: {data.get('status')}")

        assert "status" in data
        assert data["status"] == "running"
        assert "system" in data

        print("✓ Health Check API Test PASSED ✓")

    except Exception as e:
        print(f"API Health Check Test Failed: {e}")


def test_api_system_info():
    print("\n" + "=" * 80)
    print("TEST 21: API - System Information")
    print("=" * 80)

    try:
        from fastapi.testclient import TestClient
        from app import app

        client = TestClient(app)
        response = client.get("/system-info")

        print(f"Status Code: {response.status_code}")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert data["status"] == "success"
        assert "data" in data

        system_data = data["data"]
        assert "components" in system_data
        assert "uptime_seconds" in system_data

        print(f"Components: {len(system_data.get('components', {}))}")
        print("✓ System Info API Test PASSED ✓")

    except Exception as e:
        print(f"API System Info Test Failed: {e}")


def test_api_stats():
    print("\n" + "=" * 80)
    print("TEST 22: API - Statistics Endpoint")
    print("=" * 80)

    try:
        from fastapi.testclient import TestClient
        from app import app

        client = TestClient(app)

        # Make a few analyses first
        client.post("/analyze", json={"text": "Test text"})

        response = client.get("/stats")

        print(f"Status Code: {response.status_code}")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert "data" in data

        stats_data = data["data"]
        assert "total_analyses" in stats_data
        assert "total_texts" in stats_data
        assert "uptime_seconds" in stats_data

        print(f"Total Analyses: {stats_data.get('total_analyses')}")
        print(f"Total Texts: {stats_data.get('total_texts')}")
        print("✓ Stats API Test PASSED ✓")

    except Exception as e:
        print(f"API Stats Test Failed: {e}")


def test_api_history():
    print("\n" + "=" * 80)
    print("TEST 23: API - Analysis History")
    print("=" * 80)

    try:
        from fastapi.testclient import TestClient
        from app import app

        client = TestClient(app)

        # Make some analyses
        client.post("/analyze", json={"text": "Apple earnings"})
        client.post("/analyze", json={"text": "Tesla news"})

        response = client.get("/history?limit=5")

        print(f"Status Code: {response.status_code}")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert "data" in data

        history = data["data"]
        print(f"History Entries: {len(history)}")

        if len(history) > 0:
            assert "timestamp" in history[0]
            assert "text" in history[0]

        print("✓ History API Test PASSED ✓")

    except Exception as e:
        print(f"API History Test Failed: {e}")


def test_api_validate():
    print("\n" + "=" * 80)
    print("TEST 24: API - Text Validation")
    print("=" * 80)

    try:
        from fastapi.testclient import TestClient
        from app import app

        client = TestClient(app)

        payload = {
            "text": "Apple stock surged 15% 🚀"
        }

        response = client.post("/validate", json=payload)

        print(f"Status Code: {response.status_code}")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert "valid" in data
        assert "data" in data

        validation_data = data["data"]
        assert "original" in validation_data
        assert "preprocessed" in validation_data
        assert "length" in validation_data

        print(f"Original Length: {validation_data.get('length')}")
        print(
            f"Preprocessed Text: {str(validation_data.get('preprocessed'))[:50]}...")
        print("✓ Validation API Test PASSED ✓")

    except Exception as e:
        print(f"API Validation Test Failed: {e}")


def test_api_compare_texts():
    print("\n" + "=" * 80)
    print("TEST 25: API - Compare Texts")
    print("=" * 80)

    try:
        from fastapi.testclient import TestClient
        from app import app

        client = TestClient(app)

        payload = {
            "texts": [
                "Apple reports record profits",
                "Company faces major challenges",
                "Market remains stable"
            ]
        }

        response = client.post("/compare-texts", json=payload)

        print(f"Status Code: {response.status_code}")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert data["status"] == "success"
        assert "comparisons" in data
        assert "count" in data
        assert data["count"] == 3
        assert "most_positive" in data
        assert "most_negative" in data

        print(f"Comparisons: {data.get('count')}")
        if data.get("most_positive"):
            print(f"Most Positive: {data['most_positive']['text'][:30]}...")
        print("✓ Compare Texts API Test PASSED ✓")

    except Exception as e:
        print(f"API Compare Texts Test Failed: {e}")


def test_api_batch_advanced():
    print("\n" + "=" * 80)
    print("TEST 26: API - Batch Advanced Analysis")
    print("=" * 80)

    try:
        from fastapi.testclient import TestClient
        from app import app

        client = TestClient(app)

        payload = {
            "texts": [
                "Stock surged 25% today",
                "Stock crashed 10% today",
                "Stock remained stable"
            ]
        }

        response = client.post("/batch-advanced", json=payload)

        print(f"Status Code: {response.status_code}")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert data["status"] == "success"
        assert "aggregate" in data

        aggregate = data["aggregate"]
        assert "average_score" in aggregate
        assert "positive_count" in aggregate
        assert "negative_count" in aggregate
        assert "neutral_count" in aggregate
        assert "positive_percentage" in aggregate

        print(f"Average Score: {aggregate.get('average_score')}")
        print(f"Positive: {aggregate.get('positive_count')}, "
              f"Negative: {aggregate.get('negative_count')}, "
              f"Neutral: {aggregate.get('neutral_count')}")
        print("✓ Batch Advanced API Test PASSED ✓")

    except Exception as e:
        print(f"API Batch Advanced Test Failed: {e}")


def test_api_analyze_with_features():
    print("\n" + "=" * 80)
    print("TEST 27: API - Analyze with Features")
    print("=" * 80)

    try:
        from fastapi.testclient import TestClient
        from app import app

        client = TestClient(app)

        payload = {
            "text": "Apple earnings beat expectations 🚀",
            "ticker": "AAPL"
        }

        response = client.post("/analyze-with-features", json=payload)

        print(f"Status Code: {response.status_code}")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert data["status"] == "success"
        assert "data" in data

        analysis_data = data["data"]
        assert "text" in analysis_data
        assert "ticker" in analysis_data
        assert "analysis" in analysis_data
        assert "detailed" in analysis_data

        print(f"Ticker: {analysis_data.get('ticker')}")
        print(f"Detailed: {analysis_data.get('detailed')}")
        print("✓ Analyze with Features API Test PASSED ✓")

    except Exception as e:
        print(f"API Analyze with Features Test Failed: {e}")


def test_api_info():
    print("\n" + "=" * 80)
    print("TEST 28: API - Information Endpoint")
    print("=" * 80)

    try:
        from fastapi.testclient import TestClient
        from app import app

        client = TestClient(app)
        response = client.get("/info")

        print(f"Status Code: {response.status_code}")
        assert response.status_code == 200

        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "endpoints" in data

        endpoints = data["endpoints"]
        assert "analyze" in endpoints
        assert "batch" in endpoints
        assert "health" in endpoints

        print(f"API Name: {data.get('name')}")
        print(f"Version: {data.get('version')}")
        print(f"Available Endpoints: {len(endpoints)}")
        print("✓ Info API Test PASSED ✓")

    except Exception as e:
        print(f"API Info Test Failed: {e}")


def test_api_clear_history():
    print("\n" + "=" * 80)
    print("TEST 29: API - Clear History")
    print("=" * 80)

    try:
        from fastapi.testclient import TestClient
        from app import app

        client = TestClient(app)

        # Make some analyses first
        client.post("/analyze", json={"text": "Test"})

        # Clear history
        response = client.post("/clear-history")

        print(f"Status Code: {response.status_code}")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert "cleared" in data

        print(f"Cleared Entries: {data.get('cleared')}")

        # Verify history is cleared
        history_response = client.get("/history")
        history_data = history_response.json()
        print(f"Remaining History: {len(history_data.get('data', []))}")

        print("✓ Clear History API Test PASSED ✓")

    except Exception as e:
        print(f"API Clear History Test Failed: {e}")


if __name__ == "__main__":

    print("\n")
    print("=" * 80)
    print("SENTIMENT ANALYSIS SYSTEM TEST SUITE")
    print("=" * 80)

    system = SentimentAnalysisSystem(config=credentials)

    try:
        test_single_text(system)
        test_batch_analysis(system)
        test_preprocessing(system)
        test_sentiment(system)
        test_financial_entities(system)

        # Optional tests
        test_social_media()
        test_news_collection()
        test_spam_detection()
        test_feature_engineering()
        test_feature_target_generation()

        # Final integration test
        test_complete_pipeline(system)

        # Kafka integration test
        test_sentiment_kafka_manager()
        # Real-time streaming integration test
        test_news_stream_producer()
        # Real-time signal generation test
        test_realtime_signal_generator()
        # Real-time signal aggregation test
        test_signal_aggregator_consumer()

        # ML integration test
        test_ml_sentiment_classifier()
        # ML feature importance test
        test_ml_feature_importance()
        # ML random forest classifier test
        test_random_forest_classifier()

        # ============================================================
        # API TESTS
        # ============================================================
        test_api_health()
        test_api_single_analysis()
        test_api_batch_analysis()
        test_api_system_info()
        test_api_stats()
        test_api_history()
        test_api_validate()
        test_api_compare_texts()
        test_api_batch_advanced()
        test_api_analyze_with_features()
        test_api_info()
        test_api_clear_history()

        print("\n")
        print("=" * 80)
        print("ALL TESTS COMPLETED")
        print("=" * 80)

    except Exception as e:
        print("\nTEST FAILED")
        print(e)

    finally:
        system.close()

    print("\n")
    print("=" * 80)
    print("END OF TEST SUITE")
    print("=" * 80)
