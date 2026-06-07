"""Utility and Specialized Modules - Trading, backtesting, and analysis utils"""
import re
import numpy as np
import pandas as pd
from typing import Dict, List
from datetime import datetime
from collections import defaultdict
from sklearn.preprocessing import StandardScaler


class SentimentFeatureEngineer:
    """Create features for ML models from sentiment data"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = []

    def create_features(self, sentiment_df: pd.DataFrame) -> pd.DataFrame:
        df = sentiment_df.copy()
        df = df.sort_values(['ticker', 'timestamp'])

        features = []

        for ticker in df['ticker'].unique():
            ticker_data = df[df['ticker'] == ticker].copy()
            ticker_features = self._create_ticker_features(ticker_data)
            features.append(ticker_features)

        result = pd.concat(features, ignore_index=True)

        self.feature_names = [
            col for col in result.columns
            if col not in ['ticker', 'timestamp']
        ]

        return result

    def _create_ticker_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Base features
        df['sentiment'] = df['sentiment_score']
        df['weighted_sentiment'] = (
            df['sentiment_score'] * df['confidence']
        )

        # Rolling features
        for window in [5, 10, 20, 50]:

            df[f'sentiment_sma_{window}'] = (
                df['sentiment']
                .rolling(window=window)
                .mean()
            )

            df[f'sentiment_std_{window}'] = (
                df['sentiment']
                .rolling(window=window)
                .std()
            )

            df[f'confidence_sma_{window}'] = (
                df['confidence']
                .rolling(window=window)
                .mean()
            )

        # Momentum
        df['sentiment_momentum_5'] = (
            df['sentiment'].diff(5)
        )

        df['sentiment_momentum_10'] = (
            df['sentiment'].diff(10)
        )

        # EMA
        df['sentiment_ema_12'] = (
            df['sentiment']
            .ewm(span=12, adjust=False)
            .mean()
        )

        df['sentiment_ema_26'] = (
            df['sentiment']
            .ewm(span=26, adjust=False)
            .mean()
        )

        # MACD
        df['sentiment_macd'] = (
            df['sentiment_ema_12']
            - df['sentiment_ema_26']
        )

        # Volatility
        df['sentiment_volatility_10'] = (
            df['sentiment']
            .rolling(window=10)
            .std()
        )

        # Range
        df['sentiment_range_10'] = (
            df['sentiment']
            .rolling(window=10)
            .max()
            -
            df['sentiment']
            .rolling(window=10)
            .min()
        )

        # Higher moments
        df['sentiment_skew_20'] = (
            df['sentiment']
            .rolling(window=20)
            .skew()
        )

        df['sentiment_kurt_20'] = (
            df['sentiment']
            .rolling(window=20)
            .kurt()
        )

        # Change metrics
        df['sentiment_pct_change'] = (
            df['sentiment']
            .pct_change()
        )

        df['sentiment_diff'] = (
            df['sentiment']
            .diff()
        )

        # Relative to moving averages
        df['sentiment_vs_sma_20'] = (
            df['sentiment']
            - df['sentiment_sma_20']
        )

        df['sentiment_vs_sma_50'] = (
            df['sentiment']
            - df['sentiment_sma_50']
        )

        # Fixed rolling count features
        df['positive_count_10'] = (
            (df['sentiment'] > 0)
            .rolling(window=10)
            .sum()
        )

        df['negative_count_10'] = (
            (df['sentiment'] < 0)
            .rolling(window=10)
            .sum()
        )

        df['high_confidence_count_10'] = (
            (df['confidence'] > 0.7)
            .rolling(window=10)
            .sum()
        )

        df['low_confidence_count_10'] = (
            (df['confidence'] < 0.3)
            .rolling(window=10)
            .sum()
        )

        # Clean invalid values
        df.replace([np.inf, -np.inf], np.nan, inplace=True)

        return df.dropna()

    def create_target(
        self,
        sentiment_df: pd.DataFrame,
        price_df: pd.DataFrame,
        forward_periods: int = 5
    ) -> pd.DataFrame:

        merged = sentiment_df.merge(
            price_df,
            on=['ticker', 'timestamp'],
            how='left'
        )

        merged = merged.sort_values(
            ['ticker', 'timestamp']
        )

        returns = []

        for ticker in merged['ticker'].unique():

            ticker_data = (
                merged[
                    merged['ticker'] == ticker
                ]
                .copy()
            )

            ticker_data['future_price'] = (
                ticker_data['close_price']
                .shift(-forward_periods)
            )

            ticker_data['future_return'] = (
                (
                    ticker_data['future_price']
                    -
                    ticker_data['close_price']
                )
                /
                ticker_data['close_price']
            )

            ticker_data['target_class'] = pd.cut(
                ticker_data['future_return'],
                bins=[
                    -np.inf,
                    -0.01,
                    0.01,
                    np.inf
                ],
                labels=[
                    'SELL',
                    'HOLD',
                    'BUY'
                ]
            )

            returns.append(ticker_data)

        result = pd.concat(
            returns,
            ignore_index=True
        )

        return result.dropna(
            subset=['future_return']
        )

    def scale_features(
        self,
        df: pd.DataFrame,
        fit: bool = True
    ) -> pd.DataFrame:

        df = df.copy()

        if fit:
            self.scaler.fit(
                df[self.feature_names]
            )

        df[self.feature_names] = (
            self.scaler.transform(
                df[self.feature_names]
            )
        )

        return df

    def build(self, record: dict) -> pd.DataFrame:
        sentiment = record.get("sentiment", {})

        row = {
            "ticker": str(record.get("ticker", record.get("ticker") or "UNKNOWN")),
            "timestamp": record.get("timestamp", datetime.utcnow().isoformat()),

            # 🔥 force Python native types
            "sentiment_score": float(sentiment.get("ensemble_score", 0.0)),
            "confidence": float(sentiment.get("confidence", 0.0)),

            "text_length": int(len(record.get("text", ""))),
        }

        return pd.DataFrame([row])


class SentimentBacktester:
    """Backtest trading strategies based on sentiment signals"""

    def __init__(self, initial_capital: float = 100000, commission: float = 0.001, slippage: float = 0.0001):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.commission = commission
        self.slippage = slippage
        self.positions = {}
        self.trades = []
        self.portfolio_value = []

    def backtest(self, signals: pd.DataFrame, prices: pd.DataFrame, position_size: float = 0.1) -> Dict:
        self.trades = []
        self.portfolio_value = []

        data = signals.merge(
            prices, on=['ticker', 'timestamp'], how='left').sort_values('timestamp')

        for idx, row in data.iterrows():
            timestamp = row['timestamp']
            ticker = row['ticker']
            signal = row['signal']
            price = row['close']

            self._update_portfolio_value(timestamp, prices)
            if signal in ['BUY', 'STRONG_BUY']:
                self._execute_buy(ticker, price, timestamp, position_size)
            elif signal in ['SELL', 'STRONG_SELL']:
                self._execute_sell(ticker, price, timestamp)

        final_timestamp = data['timestamp'].max()
        for ticker in list(self.positions.keys()):
            final_price = prices[(prices['ticker'] == ticker) & (
                prices['timestamp'] == final_timestamp)]['close'].values[0]
            self._execute_sell(ticker, final_price, final_timestamp)

        metrics = self._calculate_metrics()
        print(
            f"Final Capital: ${self.capital:,.2f} | Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        return metrics

    def _execute_buy(self, ticker: str, price: float, timestamp: datetime, position_size: float):
        position_value = self.capital * position_size
        effective_price = price * (1 + self.slippage)
        shares = position_value / effective_price
        cost = shares * effective_price
        commission_cost = cost * self.commission
        total_cost = cost + commission_cost

        if total_cost > self.capital:
            return
        self.capital -= total_cost
        self.positions[ticker] = self.positions.get(ticker, 0) + shares
        self.trades.append({
            'timestamp': timestamp, 'ticker': ticker, 'action': 'BUY',
            'shares': shares, 'price': price, 'cost': total_cost, 'commission': commission_cost
        })

    def _execute_sell(self, ticker: str, price: float, timestamp: datetime):
        if ticker not in self.positions or self.positions[ticker] <= 0:
            return
        shares = self.positions[ticker]
        effective_price = price * (1 - self.slippage)
        proceeds = shares * effective_price
        commission_cost = proceeds * self.commission
        net_proceeds = proceeds - commission_cost

        self.capital += net_proceeds
        del self.positions[ticker]
        self.trades.append({
            'timestamp': timestamp, 'ticker': ticker, 'action': 'SELL',
            'shares': shares, 'price': price, 'proceeds': net_proceeds, 'commission': commission_cost
        })

    def _update_portfolio_value(self, timestamp: datetime, prices: pd.DataFrame):
        positions_value = 0
        for ticker, shares in self.positions.items():
            current_price = prices[(prices['ticker'] == ticker) & (
                prices['timestamp'] == timestamp)]['close'].values
            if len(current_price) > 0:
                positions_value += shares * current_price[0]
        self.portfolio_value.append({
            'timestamp': timestamp,
            'capital': self.capital,
            'positions_value': positions_value,
            'total_value': self.capital + positions_value
        })

    def _calculate_metrics(self) -> Dict:
        if not self.portfolio_value:
            return {}
        pv_df = pd.DataFrame(self.portfolio_value)
        returns = pv_df['total_value'].pct_change().dropna()

        total_return = (pv_df['total_value'].iloc[-1] /
                        self.initial_capital) - 1
        sharpe_ratio = (returns.mean() / returns.std()) * \
            np.sqrt(252) if len(returns) > 0 else 0
        cumulative_returns = (1 + returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        max_drawdown = ((cumulative_returns - running_max) / running_max).min()

        trades_df = pd.DataFrame(self.trades)
        win_rate = 0
        if len(trades_df) > 0:
            wins, total_trades = 0, 0
            for ticker in trades_df['ticker'].unique():
                ticker_trades = trades_df[trades_df['ticker'] == ticker]
                buys = ticker_trades[ticker_trades['action'] == 'BUY']
                sells = ticker_trades[ticker_trades['action'] == 'SELL']
                for (_, buy) in buys.iterrows():
                    corresponding_sell = sells[sells['timestamp']
                                               > buy['timestamp']]
                    if len(corresponding_sell) > 0:
                        sell = corresponding_sell.iloc[0]
                        if (sell['price'] - buy['price']) * buy['shares'] > 0:
                            wins += 1
                        total_trades += 1
            win_rate = wins / total_trades if total_trades > 0 else 0

        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'total_trades': len(trades_df),
            'final_capital': self.capital,
            'portfolio_value_history': pv_df
        }


class SpamClassifier:
    """Multi-stage spam detection for financial social media"""

    def __init__(self):
        self.spam_patterns = {
            'promotional': r'(?i)(pump to the moon|get rich|guaranteed returns)',
            'excessive_tickers': r'\$[A-Z]{1,5}.*\$[A-Z]{1,5}.*\$[A-Z]{1,5}',
            'excessive_caps': lambda text: (
                sum(c.isupper() for c in text) / (len(text) + 1)
            ) > 0.5
        }

    def is_spam(self, post: Dict) -> bool:
        return self.predict(post)["is_spam"]

    def predict(self, post: Dict) -> Dict:
        """
        Predict whether a post is spam and return details.
        """
        text = post.get("text", "")

        matched_rules: List[str] = []

        for pattern_name, pattern in self.spam_patterns.items():
            if isinstance(pattern, str):
                if re.search(pattern, text):
                    matched_rules.append(pattern_name)

            elif callable(pattern):
                if pattern(text):
                    matched_rules.append(pattern_name)

        return {
            "is_spam": len(matched_rules) > 0,
            "spam_score": len(matched_rules) / len(self.spam_patterns),
            "matched_rules": matched_rules
        }


class InfluenceScorer:
    """Calculate author influence for weighted sentiment aggregation"""

    def __init__(self):
        self.influence_cache = {}
        self.cache_ttl = 3600

    def score_author(self, author_metrics: Dict) -> float:
        followers = author_metrics.get('follower_count', 0)
        if followers < 100:
            network_score = 0.1
        elif followers < 1000:
            network_score = 0.3
        elif followers < 10000:
            network_score = 0.5
        else:
            network_score = 0.9
        return network_score


class SocialSignalAggregator:
    """Aggregate individual posts to ticker-level signals"""

    def aggregate_to_tickers(self, posts: List[Dict]) -> Dict[str, Dict]:
        ticker_data = defaultdict(list)
        for post in posts:
            for ticker in post.get('entities', []):
                ticker_data[ticker].append(post)

        signals = {}
        for ticker, ticker_posts in ticker_data.items():
            weighted_sentiments = []
            total_influence = 0
            for p in ticker_posts:
                sentiment_value = {'positive': 1.0, 'neutral': 0.0, 'negative': -1.0}.get(
                    p['sentiment']['sentiment'], 0.0)
                weight = p['influence_score'] * p['sentiment']['confidence']
                weighted_sentiments.append(sentiment_value * weight)
                total_influence += weight

            avg_weighted_sentiment = sum(
                weighted_sentiments) / (total_influence + 1e-8)
            signal_type = 'BUY' if avg_weighted_sentiment > 0.3 else (
                'SELL' if avg_weighted_sentiment < -0.3 else 'NEUTRAL')
            signals[ticker] = {
                'ticker': ticker,
                'signal': signal_type,
                'signal_strength': avg_weighted_sentiment,
                'timestamp': datetime.now().isoformat()
            }
        return signals
