"""Stream Processors Module - Real-time sentiment stream processing"""
from typing import Dict, List
from datetime import datetime
import time
from realtime.kafka_manager import SentimentKafkaManager
from models.transformer_analyzer import TransformerSentimentAnalyzer


class NewsStreamProducer:
    """Stream news data to Kafka"""

    def __init__(self, kafka_manager: SentimentKafkaManager):
        self.kafka_manager = kafka_manager
        self.producer = kafka_manager.create_producer()

    def stream_news(self, tickers: List[str], interval_seconds: int = 60):
        print(f"Starting news stream for {tickers}")
        while True:
            try:
                for ticker in tickers:
                    articles = self._fetch_news_for_ticker(ticker)
                    for article in articles:
                        article['ticker'] = ticker
                        article['stream_timestamp'] = datetime.now().isoformat()
                        self.producer.send(
                            self.kafka_manager.topics['raw_news'], value=article)
                self.producer.flush()
                time.sleep(interval_seconds)
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error in news stream: {e}")
                time.sleep(5)

    def _fetch_news_for_ticker(self, ticker: str) -> List[Dict]:
        return [{
            'title': f'{ticker} announces quarterly earnings',
            'content': f'Sample news content for {ticker}',
            'published_at': datetime.now().isoformat(),
            'source': 'NewsAPI'
        }]


class SentimentStreamProcessor:
    """Process sentiment from news stream"""

    def __init__(self, kafka_manager: SentimentKafkaManager):
        self.kafka_manager = kafka_manager
        self.consumer = kafka_manager.create_consumer(
            kafka_manager.topics['raw_news'], group_id='sentiment-processor')
        self.producer = kafka_manager.create_producer()
        self.sentiment_analyzer = TransformerSentimentAnalyzer()

    def process_stream(self):
        print("Starting sentiment processor...")
        try:
            for message in self.consumer:
                article = message.value
                text = f" {article.get('title', '')} {article.get('content', '')}"
                sentiment_result = self.sentiment_analyzer.get_detailed_scores(
                    text)
                processed = {
                    'ticker': article.get('ticker'),
                    'title': article.get('title'),
                    'sentiment': sentiment_result['sentiment'],
                    'confidence': sentiment_result['confidence'],
                    'all_scores': sentiment_result['all_scores'],
                    'published_at': article.get('published_at'),
                    'processed_at': datetime.now().isoformat(),
                    'source': article.get('source')
                }
                self.producer.send(
                    self.kafka_manager.topics['processed_sentiment'], value=processed)
        except KeyboardInterrupt:
            pass
        finally:
            self.consumer.close()
            self.producer.close()
