"""Realtime Module - Real-time streaming and signal generation"""
from realtime.kafka_manager import SentimentKafkaManager
from realtime.stream_processors import NewsStreamProducer, SentimentStreamProcessor
from realtime.signal_generator import RealtimeSignalGenerator, SignalAggregatorConsumer

__all__ = [
    'SentimentKafkaManager',
    'NewsStreamProducer',
    'SentimentStreamProcessor',
    'RealtimeSignalGenerator',
    'SignalAggregatorConsumer'
]
