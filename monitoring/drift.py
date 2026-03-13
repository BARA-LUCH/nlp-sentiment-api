"""monitoring/drift.py — NLP input drift detection"""
import sqlite3, json
from datetime import datetime, timedelta
from collections import Counter

DB_PATH = "data/nlp_predictions.db"

def generate_drift_report():
    try:
        conn = sqlite3.connect(DB_PATH)
        since = (datetime.now() - timedelta(days=7)).isoformat()
        rows = conn.execute(
            "SELECT type, language, text_preview FROM requests WHERE timestamp > ? LIMIT 500",
            (since,)
        ).fetchall()
        conn.close()

        if len(rows) < 5:
            return {"status": "insufficient_data", "count": len(rows),
                    "message": "Need 5+ requests. Call /analyze a few times first."}

        lang_dist    = Counter(r[1] for r in rows if r[1])
        endpoint_dist = Counter(r[0] for r in rows)
        avg_len      = sum(len(r[2]) for r in rows) / len(rows)

        alerts = []
        if lang_dist.get("he", 0) / len(rows) > 0.8:
            alerts.append("Predominantly Hebrew traffic — consider Hebrew-optimized model")
        if lang_dist.get("ar", 0) / len(rows) > 0.8:
            alerts.append("Predominantly Arabic traffic — consider Arabic-optimized model")
        if avg_len < 20:
            alerts.append("Short text inputs detected — may affect model quality")

        return {
            "generated":         datetime.now().isoformat(),
            "requests_analyzed": len(rows),
            "window":            "last 7 days",
            "language_distribution": dict(lang_dist),
            "endpoint_usage":    dict(endpoint_dist),
            "avg_text_length":   round(avg_len, 1),
            "alerts":            alerts,
            "status":            "⚠️ ALERTS" if alerts else "✅ STABLE",
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}
