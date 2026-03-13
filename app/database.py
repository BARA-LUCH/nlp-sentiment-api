"""app/database.py"""
import sqlite3, json, os
from datetime import datetime, timedelta

DB_PATH = "data/nlp_predictions.db"

def init_db():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS requests (
        id TEXT PRIMARY KEY, type TEXT, timestamp TEXT,
        text_preview TEXT, result_summary TEXT, language TEXT)""")
    conn.commit(); conn.close()
    print("✅ NLP DB ready")

def log_request(req_type, text, result):
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("INSERT INTO requests VALUES (?,?,?,?,?,?)", (
            result.get("request_id", str(__import__("uuid").uuid4())[:8]),
            req_type,
            result.get("timestamp", datetime.now().isoformat()),
            text[:80],
            json.dumps({k: v for k, v in result.items()
                        if k in ["sentiment","finbert_sentiment","trading_signal","risk_level"]}),
            result.get("language", "en"),
        ))
        conn.commit(); conn.close()
    except Exception as e:
        print(f"⚠️ Log error: {e}")

def get_stats():
    try:
        conn = sqlite3.connect(DB_PATH)
        cur  = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM requests")
        total = cur.fetchone()[0]
        cur.execute("SELECT type, COUNT(*) FROM requests GROUP BY type")
        by_type = dict(cur.fetchall())
        cur.execute("SELECT language, COUNT(*) FROM requests GROUP BY language")
        by_lang = dict(cur.fetchall())
        since = (datetime.now() - timedelta(hours=24)).isoformat()
        cur.execute("SELECT COUNT(*) FROM requests WHERE timestamp > ?", (since,))
        last_24h = cur.fetchone()[0]
        conn.close()
        return {"total_requests": total, "last_24h": last_24h,
                "by_endpoint": by_type, "by_language": by_lang}
    except Exception as e:
        return {"error": str(e)}
