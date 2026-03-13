"""
app/schemas.py — NLP API request/response schemas
"""

from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict


class SentimentRequest(BaseModel):
    text:     str = Field(..., min_length=2, max_length=5000, description="Text to analyze")
    language: Optional[str] = Field(None, description="en | he | ar | auto (default: auto)")

    class Config:
        json_schema_extra = {"example": {
            "text": "The company reported record profits this quarter, exceeding all analyst expectations.",
            "language": "en"
        }}


class SentimentResponse(BaseModel):
    request_id:     str
    text_preview:   str
    language:       str
    sentiment:      str
    confidence:     float
    scores:         Dict[str, float]
    emotion:        str
    subjectivity:   str
    word_count:     int
    timestamp:      str


class BatchSentimentRequest(BaseModel):
    texts:    List[str] = Field(..., min_items=1, max_items=100)
    language: Optional[str] = Field(None)


class BatchSentimentItem(BaseModel):
    index:      int
    text_preview: str
    sentiment:  str
    confidence: float
    emotion:    str


class BatchSentimentResponse(BaseModel):
    total:              int
    positive_count:     int
    negative_count:     int
    neutral_count:      int
    avg_confidence:     float
    dominant_sentiment: str
    results:            List[BatchSentimentItem]
    processing_time_ms: float


class FinanceRequest(BaseModel):
    text:   str = Field(..., min_length=5, max_length=2000, description="Financial news text")
    ticker: Optional[str] = Field(None, description="Stock ticker e.g. AAPL, TSLA")

    class Config:
        json_schema_extra = {"example": {
            "text": "Apple reported quarterly earnings that beat Wall Street expectations by 15%, driven by strong iPhone sales and services revenue growth.",
            "ticker": "AAPL"
        }}


class FinanceResponse(BaseModel):
    request_id:         str
    text_preview:       str
    ticker:             Optional[str]
    finbert_sentiment:  str
    finbert_confidence: float
    finbert_scores:     Dict[str, float]
    trading_signal:     str
    signal_strength:    str
    key_terms:          List[str]
    timestamp:          str


class NERRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=5000)

    class Config:
        json_schema_extra = {"example": {
            "text": "Apple CEO Tim Cook announced a $3 billion investment in Israel on Monday, meeting with Prime Minister Netanyahu in Tel Aviv."
        }}


class Entity(BaseModel):
    text:       str
    label:      str
    description: str
    start:      int
    end:        int


class NERResponse(BaseModel):
    request_id:     str
    text_preview:   str
    entities:       List[Entity]
    entity_counts:  Dict[str, int]
    unique_persons: List[str]
    unique_orgs:    List[str]
    unique_locations: List[str]
    timestamp:      str


class SummarizeRequest(BaseModel):
    text:          str = Field(..., min_length=100, max_length=10000)
    num_sentences: int = Field(3, ge=1, le=10, description="Number of summary sentences")

    class Config:
        json_schema_extra = {"example": {
            "text": "Paste a long article or document here...",
            "num_sentences": 3
        }}


class SummarizeResponse(BaseModel):
    request_id:         str
    original_length:    int
    summary:            str
    key_sentences:      List[str]
    compression_ratio:  float
    timestamp:          str


class LanguageRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=1000)

    class Config:
        json_schema_extra = {"example": {"text": "שלום עולם, זה טקסט בעברית"}}


class LanguageResponse(BaseModel):
    text_preview:   str
    detected_language: str
    language_code:  str
    confidence:     str
    script:         str
    rtl:            bool
