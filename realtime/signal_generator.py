"""Signal Generation Module - Generate trading signals from sentiment"""
from typing import Dict, Deque
from collections import deque
import numpy as np
from datetime import datetime


class RealtimeSignalGenerator:
    """Generate trading signals from real-time sentiment data"""

    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.sentiment_windows: Dict[str, Deque[float]] = {}
        self.signal_thresholds = {
            'strong_buy': 0.6,
            'buy': 0.3,
            'neutral': 0.0,
            'sell': -0.3,
            'strong_sell': -0.6
        }

    def add_sentiment(self, ticker: str, sentiment_score: float, confidence: float):
        if ticker not in self.sentiment_windows:
            self.sentiment_windows[ticker] = deque(maxlen=self.window_size)
        weighted_sentiment = sentiment_score * confidence
        self.sentiment_windows[ticker].append(weighted_sentiment)

    def calculate_signal(self, ticker: str) -> Dict:
        if ticker not in self.sentiment_windows:
            return {'signal': 'NEUTRAL', 'strength': 0.0, 'confidence': 0.0}
        window = list(self.sentiment_windows[ticker])
        if len(window) < 5:
            return {'signal': 'NEUTRAL', 'strength': 0.0, 'confidence': 0.0}

        mean_sentiment = np.mean(window)
        std_sentiment = np.std(window)
        trend = np.polyfit(range(len(window)), window, 1)[0]
        recent_mean = np.mean(window[-10:]) if len(window) >= 10 else mean_sentiment

        signal_strength = mean_sentiment
        signal_strength += 0.1 if trend > 0 else -0.1

        if signal_strength >= self.signal_thresholds['strong_buy']:
            signal_type = 'STRONG_BUY'
        elif signal_strength >= self.signal_thresholds['buy']:
            signal_type = 'BUY'
        elif signal_strength <= self.signal_thresholds['strong_sell']:
            signal_type = 'STRONG_SELL'
        elif signal_strength <= self.signal_thresholds['sell']:
            signal_type = 'SELL'
        else:
            signal_type = 'NEUTRAL'

        confidence = 1.0 - min(std_sentiment, 1.0)
        return {
            'ticker': ticker,
            'signal': signal_type,
            'strength': float(signal_strength),
            'confidence': float(confidence),
            'mean_sentiment': float(mean_sentiment),
            'trend': float(trend),
            'recent_mean': float(recent_mean),
            'samples': len(window),
            'timestamp': datetime.now().isoformat()
        }


class SignalAggregatorConsumer:
    """Consume sentiment data and generate trading signals"""

    def __init__(self, kafka_manager):
        self.kafka_manager = kafka_manager
        self.consumer = kafka_manager.create_consumer(
            kafka_manager.topics['processed_sentiment'], group_id='signal-aggregator')
        self.producer = kafka_manager.create_producer()
        self.signal_generator = RealtimeSignalGenerator(window_size=50)

    def process_signals(self):
        print("Starting signal aggregation...")
        message_count = 0
        try:
            for message in self.consumer:
                sentiment_data = message.value
                ticker = sentiment_data.get('ticker')
                sentiment_label = sentiment_data.get('sentiment', 'neutral')
                sentiment_score = {'positive': 1.0, 'neutral': 0.0, 'negative': -1.0}.get(
                    sentiment_label.lower(), 0.0)
                confidence = sentiment_data.get('confidence', 0.5)

                self.signal_generator.add_sentiment(ticker, sentiment_score, confidence)
                message_count += 1

                if message_count % 10 == 0:
                    signal = self.signal_generator.calculate_signal(ticker)
                    self.producer.send(self.kafka_manager.topics['trading_signals'], value=signal)
        except KeyboardInterrupt:
            pass
        finally:
            self.consumer.close()
            self.producer.close()
