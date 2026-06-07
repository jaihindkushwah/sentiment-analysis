"""Kafka Manager Module - Real-time streaming infrastructure"""
import json
from typing import List

from kafka import KafkaProducer, KafkaConsumer
from kafka.admin import KafkaAdminClient, NewTopic
from kafka.errors import TopicAlreadyExistsError


class SentimentKafkaManager:
    """Manage Kafka topics and streaming for sentiment data"""

    def __init__(self, bootstrap_servers: List[str] = None):
        self.bootstrap_servers = bootstrap_servers or ["localhost:9092"]

        self.admin_client = KafkaAdminClient(
            bootstrap_servers=self.bootstrap_servers
        )

        self.topics = {
            "raw_news": "raw-news-stream",
            "processed_sentiment": "processed-sentiment-stream",
            "trading_signals": "trading-signals-stream",
            "market_events": "market-events-stream",
        }

        self._create_topics()

    def _create_topics(self):
        topic_list = [
            NewTopic(
                name=self.topics["raw_news"],
                num_partitions=3,
                replication_factor=1
            ),
            NewTopic(
                name=self.topics["processed_sentiment"],
                num_partitions=3,
                replication_factor=1
            ),
            NewTopic(
                name=self.topics["trading_signals"],
                num_partitions=1,
                replication_factor=1
            ),
            NewTopic(
                name=self.topics["market_events"],
                num_partitions=2,
                replication_factor=1
            ),
        ]

        try:
            self.admin_client.create_topics(
                new_topics=topic_list,
                validate_only=False
            )
            print("Topics created successfully")

        except TopicAlreadyExistsError:
            print("Topics already exist")

    def create_producer(self) -> KafkaProducer:
        return KafkaProducer(
            bootstrap_servers=self.bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            compression_type="gzip",
            linger_ms=10,
            buffer_memory=33554432,
        )

    def create_consumer(
        self,
        topic: str,
        group_id: str = "sentiment-processor"
    ) -> KafkaConsumer:
        return KafkaConsumer(
            topic,
            bootstrap_servers=self.bootstrap_servers,
            auto_offset_reset="earliest",
            enable_auto_commit=True,
            group_id=group_id,
            value_deserializer=lambda x: json.loads(x.decode("utf-8")),
        )
