import json
import os
import sqlite3
from typing import Any, Dict, List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import config
from src.vlm_processor import FrameObservation


class FrameIndexer:
    def __init__(self, db_path: str = config.DB_PATH):
        self.db_path = db_path
        parent_dir = os.path.dirname(self.db_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._tfidf_matrix = None
        self._cached_rows: List[Dict[str, Any]] = []
        self._index_dirty = True
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS frames (
                    frame_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    lat REAL,
                    lon REAL,
                    altitude REAL,
                    battery REAL,
                    caption TEXT NOT NULL,
                    detected_objects TEXT NOT NULL,
                    confidence REAL,
                    latency_ms REAL,
                    mode TEXT
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON frames(timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_zone ON frames(zone)")
            conn.commit()

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "frame_id": row["frame_id"],
            "timestamp": row["timestamp"],
            "zone": row["zone"],
            "telemetry": {
                "lat": row["lat"],
                "lon": row["lon"],
                "altitude": row["altitude"],
                "zone": row["zone"],
                "battery": row["battery"],
            },
            "caption": row["caption"],
            "detected_objects": json.loads(row["detected_objects"]),
            "confidence": row["confidence"],
            "latency_ms": row["latency_ms"],
            "mode": row["mode"],
        }

    def index_frame(self, obs: FrameObservation) -> None:
        telemetry = obs.telemetry or {}
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO frames (
                    frame_id, timestamp, zone, lat, lon, altitude, battery,
                    caption, detected_objects, confidence, latency_ms, mode
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    obs.frame_id,
                    obs.timestamp,
                    obs.zone,
                    telemetry.get("lat"),
                    telemetry.get("lon"),
                    telemetry.get("altitude"),
                    telemetry.get("battery"),
                    obs.caption,
                    json.dumps(obs.detected_objects),
                    obs.confidence,
                    obs.latency_ms,
                    obs.mode,
                ),
            )
            conn.commit()
        self._index_dirty = True

    def index_batch(self, observations: List[FrameObservation]) -> None:
        rows = []
        for obs in observations:
            t = obs.telemetry or {}
            rows.append(
                (
                    obs.frame_id,
                    obs.timestamp,
                    obs.zone,
                    t.get("lat"),
                    t.get("lon"),
                    t.get("altitude"),
                    t.get("battery"),
                    obs.caption,
                    json.dumps(obs.detected_objects),
                    obs.confidence,
                    obs.latency_ms,
                    obs.mode,
                )
            )
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO frames (
                    frame_id, timestamp, zone, lat, lon, altitude, battery,
                    caption, detected_objects, confidence, latency_ms, mode
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
        self._index_dirty = True

    def get_all_logs(self) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM frames ORDER BY timestamp ASC, frame_id ASC").fetchall()
        return [self._row_to_dict(r) for r in rows]

    def query_by_object(self, keyword: str) -> List[Dict[str, Any]]:
        pattern = f"%{keyword.strip().lower()}%"
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT * FROM frames
                WHERE LOWER(detected_objects) LIKE ? OR LOWER(caption) LIKE ?
                ORDER BY timestamp ASC
                """,
                (pattern, pattern),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def query_by_time_range(self, start_time: str, end_time: str) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT * FROM frames
                WHERE timestamp >= ? AND timestamp <= ?
                ORDER BY timestamp ASC
                """,
                (start_time, end_time),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def query_by_zone(self, zone: str) -> List[Dict[str, Any]]:
        pattern = f"%{zone.strip().lower()}%"
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT * FROM frames
                WHERE LOWER(zone) LIKE ?
                ORDER BY timestamp ASC
                """,
                (pattern,),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def _rebuild_vector_index(self) -> None:
        self._cached_rows = self.get_all_logs()
        if not self._cached_rows:
            self._tfidf_matrix = None
            self._index_dirty = False
            return
        corpus = [
            f"{r['timestamp']} {r['zone']} {r['caption']} {' '.join(r['detected_objects'])}"
            for r in self._cached_rows
        ]
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus)
        self._index_dirty = False

    def semantic_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self._index_dirty:
            self._rebuild_vector_index()
        if self._tfidf_matrix is None or not query.strip():
            return []

        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._tfidf_matrix).flatten()
        ranked_indices = scores.argsort()[::-1][:top_k]

        results = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score > 0.0:
                item = dict(self._cached_rows[idx])
                item["similarity_score"] = round(score, 4)
                results.append(item)
        return results

    def clear(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM frames")
            conn.commit()
        self._cached_rows = []
        self._tfidf_matrix = None
        self._index_dirty = True