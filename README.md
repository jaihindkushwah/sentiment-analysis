# Sentiment Analysis System

A comprehensive sentiment analysis system for financial texts with multi-component analysis, real-time streaming support, and ML capabilities.

## Features

- **Multi-Component Analysis**: Lexicon-based + Transformer ensemble approach
- **Financial Text Preprocessing**: NER, tokenization, and text normalization
- **Real-time Streaming**: Kafka-based streaming support
- **Feature Engineering**: Advanced ML features for downstream models
- **Batch Processing**: Analyze multiple texts efficiently
- **REST API**: FastAPI-based HTTP endpoints
- **Backtesting**: Historical sentiment analysis capabilities

---

## Installation

### Prerequisites
- Python 3.8+
- pip (Python package manager)
- Virtual environment (recommended)

### Step 1: Clone or Download the Project

```bash
cd sentiment-analysis
```

### Step 2: Create and Activate Virtual Environment

**On Windows:**
```bash
python -m venv env
env\Scripts\activate
```

**On macOS/Linux:**
```bash
python -m venv env
source env/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs all required packages:
- Data processing: pandas, numpy
- NLP: nltk, spacy, transformers, torch
- ML: scikit-learn, joblib
- API: fastapi, uvicorn
- Testing: pytest, pytest-cov
- Real-time: kafka-python
- And more...

---

## Environment Setup (.env)

### Step 1: Copy the Example File

```bash
cp .env.example .env
```

### Step 2: Add Your API Keys

Open `.env` file and fill in your credentials:

```env
# Twitter API Credentials
TWITTER_API_KEY="your_twitter_api_key"
TWITTER_BEARER_TOKEN="your_twitter_bearer_token"

# Reddit Credentials
REDDIT_CLIENT_ID="your_reddit_client_id"
REDDIT_CLIENT_SECRET="your_reddit_client_secret"

# News & Finance APIs
NEWSAPI_KEY="your_newsapi_key"
ALPHA_VANTAGE_KEY="your_alpha_vantage_key"
FINNHUB_KEY="your_finnhub_key"
```

### Step 3: Verify Environment Loading

The project uses `python-dotenv` to automatically load these variables:

```python
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("TWITTER_API_KEY")
```

**Note**: Never commit `.env` to version control. It's already in `.gitignore`.

---

## Usage

### Option 1: Core Engine (main.py)

Run the sentiment analysis system as a standalone module:

```bash
python main.py
```

This script:
1. Initializes the sentiment analysis system
2. Shows system status and initialized components
3. Performs single text analysis sample
4. Performs batch analysis sample
5. Cleans up resources

**Example Output:**
```
============================================================
SENTIMENT ANALYSIS SYSTEM - CORE ENGINE
============================================================

[1/3] System Status:
Status: ready
Components initialized: 5

[2/3] Single Text Analysis Sample:
Input: Apple stock is going to moon 🚀
Sentiment: positive
Score: 0.895

[3/3] Batch Analysis Sample:
  1. Stock surged 15% today → positive
  2. Market crashed badly → negative
  3. Company holds meeting → neutral
```

### Option 2: REST API (app.py)

Run the FastAPI server:

```bash
python app.py
```

Or with uvicorn directly:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

#### Main Endpoints:

**1. Single Text Analysis**
```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Apple stock surged 15% after strong earnings",
    "ticker": "AAPL"
  }'
```

**2. Batch Analysis**
```bash
curl -X POST "http://localhost:8000/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "Stock surged 15% today",
      "Market crashed badly",
      "Company holds meeting"
    ]
  }'
```

**3. Batch Analysis with Advanced Statistics**
```bash
curl -X POST "http://localhost:8000/batch-advanced" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "Positive text here",
      "Negative text here"
    ]
  }'
```

**4. Compare Multiple Texts**
```bash
curl -X POST "http://localhost:8000/compare-texts" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "Company reports strong earnings",
      "Company reports weak earnings"
    ]
  }'
```

**5. Validate and Preprocess**
```bash
curl -X POST "http://localhost:8000/validate" \
  -H "Content-Type: application/json" \
  -d '{"text": "Your text here"}'
```

**6. System Health Check**
```bash
curl "http://localhost:8000/health"
```

**7. API Statistics**
```bash
curl "http://localhost:8000/stats"
```

**8. Analysis History**
```bash
curl "http://localhost:8000/history?limit=10"
```

**9. API Info**
```bash
curl "http://localhost:8000/info"
```

#### Interactive Documentation

FastAPI provides interactive API docs:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

Visit these URLs in your browser to test endpoints interactively.

### Option 3: Programmatic Usage

```python
from main import SentimentAnalysisSystem

# Initialize system
system = SentimentAnalysisSystem(enable_logging=True)

# Single text analysis
result = system.analyze_text("Apple stock surged 15% after earnings")
print(result["sentiment"])

# Batch analysis
texts = [
    "Stock surged 15% today",
    "Market crashed badly",
    "Company holds meeting"
]
results = system.batch_analyze_texts(texts, show_progress=True)

# System info
info = system.get_system_info()
print(info)

# Cleanup
system.close()
```

---

## Testing

### Option 1: Run Basic Tests (test.py)

```bash
python test.py
```

This script runs:
- Single text analysis
- Batch analysis
- Text preprocessing
- Feature engineering
- Ensemble analysis
- And more...

### Option 2: Run Pytest Suite (tests_improved.py)

```bash
# Run all tests
pytest tests_improved.py -v

# Run specific test class
pytest tests_improved.py::TestSingleTextAnalysis -v

# Run with coverage report
pytest tests_improved.py --cov=. --cov-report=html
```

#### Test Coverage:

**test.py** contains:
- Single text analysis
- Batch analysis
- Preprocessing tests
- Feature engineering tests
- Ensemble analysis tests
- ML classifier tests
- And more comprehensive tests

**tests_improved.py** (pytest) covers:
- Single text analysis (positive, negative, neutral)
- Batch analysis with multiple texts
- Preprocessing pipeline
- Feature engineering
- Spam classification
- Text validation
- Performance metrics
- Error handling

#### Run Coverage Report

```bash
pytest tests_improved.py --cov=. --cov-report=html
open htmlcov/index.html  # View HTML report
```

### Test Report (tests_improved.py Execution)

**Execution Date**: 2024-06-07  
**Test Framework**: pytest v9.0.3  
**Python Version**: 3.14.4  
**Total Tests**: 37  
**Passed**: 37 ✓  
**Failed**: 0  
**Execution Time**: 94.94s

#### Test Results Summary

```
platform win32 -- Python 3.14.4, pytest-9.0.3, pluggy-1.6.0
rootdir: A:\ai-engineering\sentiment-analsis

Test Coverage:
  ✓ TestSingleTextAnalysis (6 tests)
    - Positive text analysis
    - Negative text analysis
    - Neutral text analysis
    - Text with ticker symbol
    - Empty text handling
    - Very long text processing

  ✓ TestBatchAnalysis (4 tests)
    - Batch analysis with multiple texts
    - Batch analysis consistency
    - Empty batch handling
    - Single text batch processing

  ✓ TestPreprocessing (6 tests)
    - Basic text preprocessing
    - Token generation
    - Entity recognition
    - Metric extraction
    - Processing time tracking
    - Special characters handling

  ✓ TestSentimentAnalysis (3 tests)
    - Ensemble sentiment scoring
    - Sentiment components validation
    - Confidence scoring

  ✓ TestFeatureEngineering (3 tests)
    - Feature creation
    - Feature scaling
    - Required features presence validation

  ✓ TestSpamDetection (3 tests)
    - Spam classifier for legitimate texts
    - Spam classifier for suspicious texts
    - Spam score range validation

  ✓ TestDataTypes (4 tests)
    - analyze_text return type validation
    - Sentiment score is float type
    - Confidence score is float type
    - Features is dict type

  ✓ TestErrorHandling (4 tests)
    - None input handling
    - Special encoding characters handling
    - Whitespace-only text handling
    - Numeric text handling

  ✓ TestPerformance (2 tests)
    - Single text performance
    - Batch processing efficiency

  ✓ TestIntegration (2 tests)
    - End-to-end pipeline
    - Multiple texts pipeline

Final Result: ================= 37 passed, 68 warnings in 94.94s =================
```

#### Test Categories Breakdown

| Category | Tests | Status |
|----------|-------|--------|
| Single Text Analysis | 6 | ✓ PASS |
| Batch Analysis | 4 | ✓ PASS |
| Preprocessing | 6 | ✓ PASS |
| Sentiment Analysis | 3 | ✓ PASS |
| Feature Engineering | 3 | ✓ PASS |
| Spam Detection | 3 | ✓ PASS |
| Data Types | 4 | ✓ PASS |
| Error Handling | 4 | ✓ PASS |
| Performance | 2 | ✓ PASS |
| Integration | 2 | ✓ PASS |
| **Total** | **37** | **✓ PASS** |

#### Key Metrics

- **Success Rate**: 100% (37/37 tests)
- **Average Test Duration**: ~2.57s per test
- **System**: Windows 11 Pro (win32)
- **Pipeline Status**: All core components operational

---

## Project Structure

```
sentiment-analysis/
├── main.py                    # Core engine orchestrator
├── app.py                     # FastAPI REST API
├── test.py                    # Comprehensive test suite
├── tests_improved.py          # Pytest test suite
├── requirements.txt           # Python dependencies
├── .env.example              # Example environment variables
├── .env                      # Your environment variables (not in git)
├── dockerfile                # Docker image definition
├── docker-compose.yaml       # Multi-container Docker setup (Kafka, Zookeeper, API)
├── preprocessing/            # Text preprocessing modules
├── models/                   # Sentiment analysis models
├── realtime/                 # Kafka streaming components
├── utils/                    # Utility functions and helpers
└── data/                     # Data collection modules
```

---

## Configuration

### Custom Configuration

```python
from main import SentimentAnalysisSystem

config = {
    "kafka_brokers": ["localhost:9092"],
    "model_type": "ensemble",
    "preprocessing_level": "comprehensive"
}

system = SentimentAnalysisSystem(config=config, enable_logging=True)
```

---

## Docker Deployment

### Option 1: Quick Start with Docker Compose (Recommended)

Run the entire stack including Kafka, Zookeeper, and the sentiment analysis API:

```bash
docker-compose up
```

This starts all services:
- **Zookeeper** (port 2181): Message broker coordination
- **Kafka** (port 9092): Real-time streaming support
- **Kafka UI** (port 8080): Web interface to monitor Kafka
- **Sentiment Analysis API** (port 8000): FastAPI server

#### Access the Services

- **API**: http://localhost:8000
- **Swagger Docs**: http://localhost:8000/docs
- **Kafka UI**: http://localhost:8080

#### Example: Send Request to Docker API

```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Apple stock surged 15% after strong earnings",
    "ticker": "AAPL"
  }'
```

#### Stop All Services

```bash
docker-compose down
```

### Option 2: Build and Run Individual Docker Image

Build the Docker image:

```bash
docker build -t sentiment-analysis .
```

Run standalone (without Kafka):

```bash
docker run -p 8000:8000 sentiment-analysis
```

The API will be available at `http://localhost:8000`

---

## Troubleshooting

### Issue: ModuleNotFoundError
**Solution**: Make sure you've installed all requirements:
```bash
pip install -r requirements.txt
```

### Issue: NLTK data missing
**Solution**: Download required data:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')
```

### Issue: API port already in use
**Solution**: Use a different port:
```bash
uvicorn app:app --port 8001
```

### Issue: .env variables not loading
**Solution**: Ensure `.env` is in the project root and restart your Python process.

---

## API Response Examples

### Single Analysis Response
```json
{
  "status": "success",
  "data": {
    "preprocessed": "apple stock surge ...",
    "sentiment": {
      "ensemble_sentiment": "positive",
      "ensemble_score": 0.895,
      "confidence": 0.87
    },
    "features": {
      "text_length": 48,
      "word_count": 8,
      "sentiment_feature": 0.89
    }
  },
  "timestamp": "2024-06-07T10:30:45.123456"
}
```

### Batch Advanced Response
```json
{
  "status": "success",
  "count": 3,
  "results": [...],
  "aggregate": {
    "average_score": 0.456,
    "positive_count": 2,
    "negative_count": 1,
    "neutral_count": 0,
    "positive_percentage": 66.67
  },
  "timestamp": "2024-06-07T10:30:45.123456"
}
```

---

## Performance Tips

1. **Batch Processing**: Use `/batch` for multiple texts instead of individual requests
2. **Caching**: Results are cached in memory for recent analyses
3. **Async Processing**: API uses asyncio for concurrent request handling
4. **GPU Support**: Install `torch-cuda` for GPU acceleration

---

## Contributing

1. Create a feature branch
2. Make your changes
3. Run tests: `pytest tests_improved.py`
4. Submit a pull request

---

## License

This project is licensed under the MIT License.

---

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review test files for usage examples
3. Check API documentation at `/docs` endpoint

---

## Version

**Current Version**: 1.0.0

Last Updated: 2024-06-07
