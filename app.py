from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import asyncio
from main import SentimentAnalysisSystem
from datetime import datetime

app = FastAPI(
    title="Sentiment Analysis API",
    description="Advanced sentiment analysis with multiple endpoints",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow all origins
    allow_credentials=True,
    allow_methods=["*"],   # GET, POST, PUT, DELETE, etc.
    allow_headers=["*"],   # all headers
)

system = SentimentAnalysisSystem()

# In-memory cache for analysis history
analysis_history: List[Dict[str, Any]] = []
stats = {
    "total_analyses": 0,
    "total_texts": 0,
    "total_batch_operations": 0,
    "start_time": datetime.now()
}


# ============================================
# REQUEST/RESPONSE MODELS
# ============================================
class SingleAnalysisRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    ticker: Optional[str] = None

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Apple stock surged 15% after strong earnings",
                "ticker": "AAPL"
            }
        }


class BatchAnalysisRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1, max_items=100)
    show_progress: Optional[bool] = False

    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "Apple stock surged 15%",
                    "Tesla stock crashed"
                ]
            }
        }


class ComparisonRequest(BaseModel):
    texts: List[str] = Field(..., min_items=2, max_items=10)

    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "Company reports strong earnings",
                    "Company reports weak earnings"
                ]
            }
        }


class AnalysisResponse(BaseModel):
    status: str
    data: Dict[str, Any]
    timestamp: datetime


# ============================================
# CORE ENDPOINTS
# ============================================
@app.post("/analyze", response_model=AnalysisResponse)
async def analyze(payload: SingleAnalysisRequest):
    """Analyze sentiment of a single text"""
    try:
        result = await asyncio.to_thread(
            system.analyze_text,
            payload.text,
            payload.ticker
        )

        # Update statistics
        stats["total_analyses"] += 1
        stats["total_texts"] += 1

        # Store in history
        analysis_entry = {
            "timestamp": datetime.now(),
            "text": payload.text[:100],  # Store first 100 chars
            "ticker": payload.ticker,
            "sentiment": result.get("sentiment", {}).get("ensemble_sentiment"),
            "score": result.get("sentiment", {}).get("ensemble_score")
        }
        analysis_history.append(analysis_entry)

        return AnalysisResponse(
            status="success",
            data=result,
            timestamp=datetime.now()
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/batch")
async def batch(payload: BatchAnalysisRequest):
    """Batch analyze multiple texts"""
    try:
        results = await asyncio.gather(*[
            asyncio.to_thread(system.analyze_text, t)
            for t in payload.texts
        ])

        # Update statistics
        stats["total_batch_operations"] += 1
        stats["total_texts"] += len(payload.texts)

        return {
            "status": "success",
            "count": len(results),
            "results": results,
            "timestamp": datetime.now()
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/health")
def health():
    """Health check endpoint"""
    return {
        "status": "running",
        "timestamp": datetime.now(),
        "system": system.get_system_info()
    }


# ============================================
# SYSTEM INFORMATION ENDPOINTS
# ============================================
@app.get("/system-info")
def get_system_info():
    """Get detailed system information"""
    try:
        info = system.get_system_info()
        return {
            "status": "success",
            "data": info,
            "timestamp": datetime.now()
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
def get_stats():
    """Get API usage statistics"""
    uptime = (datetime.now() - stats["start_time"]).total_seconds()
    return {
        "status": "success",
        "data": {
            "total_analyses": stats["total_analyses"],
            "total_texts": stats["total_texts"],
            "total_batch_operations": stats["total_batch_operations"],
            "uptime_seconds": uptime,
            "avg_texts_per_batch": (
                stats["total_texts"] / stats["total_batch_operations"]
                if stats["total_batch_operations"] > 0 else 0
            ),
            "history_size": len(analysis_history)
        },
        "timestamp": datetime.now()
    }


@app.get("/history")
def get_history(limit: int = 10):
    """Get recent analysis history"""
    if limit < 1 or limit > 100:
        raise HTTPException(
            status_code=400, detail="Limit must be between 1 and 100")

    return {
        "status": "success",
        "data": analysis_history[-limit:],
        "timestamp": datetime.now()
    }


# ============================================
# ADVANCED ANALYSIS ENDPOINTS
# ============================================
@app.post("/analyze-with-features")
async def analyze_with_features(payload: SingleAnalysisRequest):
    """Analyze text with detailed feature extraction"""
    try:
        result = await asyncio.to_thread(
            system.analyze_text,
            payload.text,
            payload.ticker
        )

        return {
            "status": "success",
            "data": {
                "text": payload.text,
                "ticker": payload.ticker,
                "analysis": result,
                "detailed": True
            },
            "timestamp": datetime.now()
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/batch-advanced")
async def batch_advanced(payload: BatchAnalysisRequest):
    """Batch analyze with advanced options"""
    try:
        results = await asyncio.gather(*[
            asyncio.to_thread(system.analyze_text, t)
            for t in payload.texts
        ])

        # Calculate aggregate statistics
        sentiments = [r.get("sentiment", {}).get(
            "ensemble_sentiment") for r in results]
        scores = [r.get("sentiment", {}).get("ensemble_score", 0)
                  for r in results]

        avg_score = sum(scores) / len(scores) if scores else 0
        positive_count = sum(1 for s in sentiments if s == "positive")
        negative_count = sum(1 for s in sentiments if s == "negative")
        neutral_count = sum(1 for s in sentiments if s == "neutral")

        return {
            "status": "success",
            "count": len(results),
            "results": results,
            "aggregate": {
                "average_score": round(avg_score, 4),
                "positive_count": positive_count,
                "negative_count": negative_count,
                "neutral_count": neutral_count,
                "positive_percentage": round(
                    (positive_count / len(results) * 100) if results else 0, 2
                )
            },
            "timestamp": datetime.now()
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/validate")
def validate_text(payload: SingleAnalysisRequest):
    """Validate and preprocess text"""
    try:
        preprocessed = system.preprocessor.preprocess(payload.text)

        return {
            "status": "success",
            "valid": True,
            "data": {
                "original": payload.text,
                "preprocessed": preprocessed,
                "length": len(payload.text),
                "preprocessed_length": len(preprocessed) if isinstance(preprocessed, str) else len(str(preprocessed))
            },
            "timestamp": datetime.now()
        }

    except Exception as e:
        return {
            "status": "error",
            "valid": False,
            "error": str(e),
            "timestamp": datetime.now()
        }


@app.post("/compare-texts")
async def compare_texts(payload: ComparisonRequest):
    """Compare sentiment across multiple texts"""
    try:
        results = await asyncio.gather(*[
            asyncio.to_thread(system.analyze_text, t)
            for t in payload.texts
        ])

        comparison = []
        for text, result in zip(payload.texts, results):
            sentiment = result.get("sentiment", {})
            comparison.append({
                "text": text[:100],
                "sentiment": sentiment.get("ensemble_sentiment"),
                "score": sentiment.get("ensemble_score"),
                "confidence": sentiment.get("confidence", 0)
            })

        # Find most positive and most negative
        sorted_by_score = sorted(
            comparison,
            key=lambda x: x.get("score", 0),
            reverse=True
        )

        return {
            "status": "success",
            "count": len(comparison),
            "comparisons": comparison,
            "most_positive": sorted_by_score[0] if sorted_by_score else None,
            "most_negative": sorted_by_score[-1] if sorted_by_score else None,
            "timestamp": datetime.now()
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================
# UTILITY ENDPOINTS
# ============================================
@app.post("/clear-history")
def clear_history():
    """Clear analysis history (for testing purposes)"""
    global analysis_history
    count = len(analysis_history)
    analysis_history = []

    return {
        "status": "success",
        "cleared": count,
        "timestamp": datetime.now()
    }


@app.get("/info")
def get_info():
    """Get API information"""
    return {
        "name": "Sentiment Analysis API",
        "version": "1.0.0",
        "description": "Advanced sentiment analysis with multiple analysis methods",
        "endpoints": {
            "analyze": "POST /analyze - Single text analysis",
            "batch": "POST /batch - Batch text analysis",
            "analyze_with_features": "POST /analyze-with-features - Analysis with detailed features",
            "batch_advanced": "POST /batch-advanced - Batch with aggregate statistics",
            "validate": "POST /validate - Validate and preprocess text",
            "compare_texts": "POST /compare-texts - Compare sentiment across texts",
            "system_info": "GET /system-info - Get system information",
            "stats": "GET /stats - Get API statistics",
            "history": "GET /history - Get analysis history",
            "health": "GET /health - Health check",
            "info": "GET /info - API information"
        },
        "timestamp": datetime.now()
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

    system.close()
