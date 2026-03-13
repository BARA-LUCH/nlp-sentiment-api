"""tests/test_api.py — NLP API test suite — Run: pytest tests/ -v"""
import pytest
from fastapi.testclient import TestClient
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.main import app

client = TestClient(app)

EN_TEXT    = "Apple reported record quarterly earnings, beating Wall Street expectations by 15%."
HE_TEXT    = "חברת אפל דיווחה על רווחים שיא ברבעון זה, עם גידול משמעותי בהכנסות."
AR_TEXT    = "أعلنت شركة آبل عن أرباح قياسية هذا الربع مع نمو ملحوظ في الإيرادات."
FINANCE    = "Tesla missed earnings estimates as vehicle deliveries fell short of analyst forecasts."
LONG_TEXT  = """
Artificial intelligence is transforming the healthcare industry in unprecedented ways.
Machine learning algorithms can now detect cancer with greater accuracy than experienced radiologists.
Companies like Google, Microsoft, and Amazon are investing billions in healthcare AI.
In Israel, startups like Medial EarlySign and Nanox are leading the global healthtech revolution.
The global AI healthcare market is expected to reach $45 billion by 2026.
These innovations are saving lives and reducing costs for hospitals worldwide.
Tel Aviv has emerged as a leading hub for medical AI research and development.
"""
NER_TEXT   = "Apple CEO Tim Cook announced a $3 billion investment in Tel Aviv on Monday, meeting Prime Minister Netanyahu."


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert "Hebrew" in r.json()["languages"]

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["models"] == "loaded"

def test_sentiment_english():
    r = client.post("/analyze", json={"text": EN_TEXT})
    assert r.status_code == 200
    d = r.json()
    assert d["sentiment"] in ["positive","negative","neutral"]
    assert 0 <= d["confidence"] <= 1
    assert d["language"] == "English"

def test_sentiment_hebrew():
    r = client.post("/analyze", json={"text": HE_TEXT})
    assert r.status_code == 200
    d = r.json()
    assert d["language"] == "Hebrew"
    assert d["sentiment"] in ["positive","negative","neutral"]

def test_sentiment_arabic():
    r = client.post("/analyze", json={"text": AR_TEXT})
    assert r.status_code == 200
    assert r.json()["language"] == "Arabic"

def test_sentiment_positive_signal():
    r = client.post("/analyze", json={"text": "Outstanding results, record profits, strong growth!"})
    assert r.json()["sentiment"] == "positive"

def test_sentiment_negative_signal():
    r = client.post("/analyze", json={"text": "Terrible losses, massive decline, company failed completely."})
    assert r.json()["sentiment"] == "negative"

def test_sentiment_too_short():
    r = client.post("/analyze", json={"text": "x"})
    assert r.status_code == 422

def test_batch_sentiment():
    r = client.post("/analyze/batch", json={"texts": [EN_TEXT, HE_TEXT, AR_TEXT, FINANCE]})
    assert r.status_code == 200
    d = r.json()
    assert d["total"] == 4
    assert len(d["results"]) == 4
    assert "dominant_sentiment" in d
    assert "processing_time_ms" in d

def test_batch_too_large():
    r = client.post("/analyze/batch", json={"texts": ["text"] * 101})
    assert r.status_code == 400

def test_finance_sentiment():
    r = client.post("/finance/sentiment", json={"text": FINANCE, "ticker": "TSLA"})
    assert r.status_code == 200
    d = r.json()
    assert d["finbert_sentiment"] in ["positive","negative","neutral"]
    assert d["trading_signal"] in ["BUY","SELL","HOLD"]
    assert d["ticker"] == "TSLA"

def test_finance_positive():
    r = client.post("/finance/sentiment", json={
        "text": "Company beat earnings, record revenue, strong guidance upgrade."})
    assert r.json()["trading_signal"] == "BUY"

def test_ner_extraction():
    r = client.post("/entities", json={"text": NER_TEXT})
    assert r.status_code == 200
    d = r.json()
    assert "Apple" in d["unique_orgs"] or len(d["entities"]) > 0
    assert "Tel Aviv" in d["unique_locations"]
    assert "entity_counts" in d

def test_summarize():
    r = client.post("/summarize", json={"text": LONG_TEXT.strip(), "num_sentences": 3})
    assert r.status_code == 200
    d = r.json()
    assert len(d["key_sentences"]) <= 3
    assert d["compression_ratio"] <= 1.0
    assert len(d["summary"]) > 0

def test_summarize_too_short():
    r = client.post("/summarize", json={"text": "Too short.", "num_sentences": 3})
    assert r.status_code == 422

def test_language_detect_hebrew():
    r = client.post("/detect/language", json={"text": HE_TEXT})
    assert r.status_code == 200
    assert r.json()["language_code"] == "he"
    assert r.json()["rtl"] == True

def test_language_detect_arabic():
    r = client.post("/detect/language", json={"text": AR_TEXT})
    assert r.json()["language_code"] == "ar"

def test_language_detect_english():
    r = client.post("/detect/language", json={"text": EN_TEXT})
    assert r.json()["language_code"] == "en"

def test_stats():
    r = client.get("/stats")
    assert r.status_code == 200

def test_drift():
    r = client.get("/monitor/drift")
    assert r.status_code == 200
