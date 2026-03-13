"""
app/main.py — Multilingual NLP Analysis API
FastAPI + FinBERT + HuggingFace + NER + Summarization
Hebrew · Arabic · English
Built by Bara Luch
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import time
import uvicorn

from app.models import NLPModels
from app.schemas import (
    SentimentRequest, SentimentResponse,
    BatchSentimentRequest, BatchSentimentResponse,
    FinanceRequest, FinanceResponse,
    NERRequest, NERResponse,
    SummarizeRequest, SummarizeResponse,
    LanguageRequest, LanguageResponse,
)
from app.database import init_db, log_request, get_stats
from app.health import get_health

nlp = NLPModels()

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🤖 Starting Multilingual NLP API...")
    init_db()
    nlp.load()
    print("✅ All models loaded")
    yield

app = FastAPI(
    title="Multilingual NLP Analysis API",
    description="""
## 🤖 Production Multilingual NLP API

Built by **Bara Luch** — NLP Engineer & ML Engineer

### Languages Supported
🇮🇱 Hebrew · 🇸🇦 Arabic · 🇺🇸 English

### Models
- **FinBERT** — Financial sentiment analysis (ProsusAI/finbert)
- **General Sentiment** — Multilingual BERT sentiment
- **NER** — Named Entity Recognition (persons, orgs, locations, dates)
- **Summarization** — Extractive text summarization
- **Language Detection** — Auto-detect Hebrew / Arabic / English

### Use Cases
- Financial news sentiment for trading signals
- Hebrew/Arabic social media monitoring
- Document summarization for legal/medical text
- Entity extraction for business intelligence
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    response.headers["X-Response-Time"] = f"{(time.time()-start)*1000:.1f}ms"
    return response


@app.get("/", tags=["Root"])
async def root():
    return {
        "api":      "Multilingual NLP Analysis API",
        "version":  "1.0.0",
        "author":   "Bara Luch",
        "languages": ["Hebrew", "Arabic", "English"],
        "models":   ["FinBERT", "Multilingual BERT", "NER", "Summarization"],
        "docs":     "/docs",
        "github":   "https://github.com/BARA-LUCH",
    }


@app.get("/health", tags=["Monitoring"])
async def health():
    return get_health(nlp)


@app.post("/analyze", response_model=SentimentResponse, tags=["Sentiment"])
async def analyze_sentiment(request: SentimentRequest):
    """
    Analyze sentiment of any text — Hebrew, Arabic, or English.
    Auto-detects language. Returns sentiment, confidence, emotion, and subjectivity.
    """
    try:
        result = nlp.analyze_sentiment(request.text, request.language)
        log_request("sentiment", request.text, result)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/batch", response_model=BatchSentimentResponse, tags=["Sentiment"])
async def analyze_batch(request: BatchSentimentRequest):
    """Analyze sentiment for up to 100 texts in one call."""
    if len(request.texts) > 100:
        raise HTTPException(status_code=400, detail="Max 100 texts per batch")
    try:
        return nlp.analyze_batch(request.texts, request.language)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/finance/sentiment", response_model=FinanceResponse, tags=["Finance NLP"])
async def finance_sentiment(request: FinanceRequest):
    """
    Financial sentiment using FinBERT (ProsusAI/finbert).
    Classifies financial text as positive / negative / neutral.
    Includes trading signal and confidence score.
    """
    try:
        result = nlp.analyze_finance(request.text, request.ticker)
        log_request("finance", request.text, result)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/entities", response_model=NERResponse, tags=["NER"])
async def extract_entities(request: NERRequest):
    """
    Named Entity Recognition — extracts persons, organizations,
    locations, dates, and financial figures from text.
    """
    try:
        result = nlp.extract_entities(request.text)
        log_request("ner", request.text, result)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/summarize", response_model=SummarizeResponse, tags=["Summarization"])
async def summarize(request: SummarizeRequest):
    """
    Extractive text summarization.
    Returns key sentences ranked by importance score.
    """
    try:
        result = nlp.summarize(request.text, request.num_sentences)
        log_request("summarize", request.text, result)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/detect/language", response_model=LanguageResponse, tags=["Language"])
async def detect_language(request: LanguageRequest):
    """Detect whether text is Hebrew, Arabic, English, or other."""
    try:
        return nlp.detect_language(request.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", tags=["Monitoring"])
async def stats():
    return get_stats()


@app.get("/monitor/drift", tags=["Monitoring"])
async def drift():
    from monitoring.drift import generate_drift_report
    return generate_drift_report()


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8002, reload=True)
