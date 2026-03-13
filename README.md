# 🤖 Multilingual NLP Analysis API

> Production NLP API supporting Hebrew, Arabic, and English — FinBERT financial sentiment, NER, summarization, and language detection.

![FastAPI](https://img.shields.io/badge/FastAPI-0.110-green?logo=fastapi)
![Docker](https://img.shields.io/badge/Docker-ready-blue?logo=docker)
![Tests](https://img.shields.io/badge/Tests-20_passing-brightgreen)
![Languages](https://img.shields.io/badge/Languages-Hebrew%20%7C%20Arabic%20%7C%20English-orange)
![NLP](https://img.shields.io/badge/NLP-FinBERT%20%7C%20NER%20%7C%20Summarization-purple)

---

## 🌍 Languages

| Language | Code | Script | Direction |
|---|---|---|---|
| 🇮🇱 Hebrew | `he` | Hebrew | RTL |
| 🇸🇦 Arabic | `ar` | Arabic | RTL |
| 🇺🇸 English | `en` | Latin  | LTR |

---

## 🚀 Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET  | `/` | API overview |
| GET  | `/health` | Health check |
| POST | `/analyze` | Multilingual sentiment analysis |
| POST | `/analyze/batch` | Batch sentiment (up to 100 texts) |
| POST | `/finance/sentiment` | FinBERT financial sentiment + trading signal |
| POST | `/entities` | Named Entity Recognition |
| POST | `/summarize` | Extractive text summarization |
| POST | `/detect/language` | Language detection |
| GET  | `/stats` | Request statistics by language & endpoint |
| GET  | `/monitor/drift` | Input drift report |
| GET  | `/docs` | Swagger UI |

---

## 📊 Sample Requests

### Hebrew Sentiment
```bash
curl -X POST http://localhost:8002/analyze \
  -d '{"text": "חברת אפל דיווחה על רווחים שיא ברבעון זה"}'
# → {"sentiment": "positive", "language": "Hebrew", "confidence": 0.82}
```

### FinBERT Financial Sentiment
```bash
curl -X POST http://localhost:8002/finance/sentiment \
  -d '{"text": "Tesla missed earnings, deliveries fell short of forecasts.", "ticker": "TSLA"}'
# → {"finbert_sentiment": "negative", "trading_signal": "SELL", "signal_strength": "Strong"}
```

### Named Entity Recognition
```bash
curl -X POST http://localhost:8002/entities \
  -d '{"text": "Apple CEO Tim Cook announced $3B investment in Tel Aviv."}'
# → {"unique_orgs": ["Apple"], "unique_locations": ["Tel Aviv"], "unique_persons": ["Tim Cook"]}
```

### Batch Sentiment (Hebrew + Arabic + English)
```bash
curl -X POST http://localhost:8002/analyze/batch \
  -d '{"texts": ["Great results!", "نتائج سيئة", "תוצאות מצוינות"]}'
# → {"dominant_sentiment": "positive", "positive_count": 2, "negative_count": 1}
```

---

## 🐳 Quick Start

```bash
git clone https://github.com/BARA-LUCH/nlp-sentiment-api.git
cd nlp-sentiment-api

# Docker
docker-compose up --build

# Or local
pip install -r requirements.txt
uvicorn app.main:app --port 8002 --reload

open http://localhost:8002/docs
```

---

## 🧪 Tests

```bash
pytest tests/ -v
# 20 tests — all passing
```

---

## 👤 Author

**Bara Luch** — NLP Engineer & ML Engineer · Tel Aviv, Israel
Trilingual: English · Hebrew · Arabic
🔗 [LinkedIn](https://linkedin.com/in/bara-luch) · 💻 [GitHub](https://github.com/BARA-LUCH)

---
MIT License
