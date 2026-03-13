"""app/health.py"""
import os, sqlite3
from datetime import datetime

def get_health(nlp):
    db_ok = os.path.exists("data/nlp_predictions.db")
    return {
        "status":    "healthy" if nlp.loaded else "degraded",
        "timestamp": datetime.now().isoformat(),
        "models":    "loaded" if nlp.loaded else "not loaded",
        "database":  "connected" if db_ok else "initializing",
        "languages": ["Hebrew", "Arabic", "English"],
        "author":    "Bara Luch",
    }
