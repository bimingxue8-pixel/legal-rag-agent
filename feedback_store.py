"""反馈数据落库（SQLite，线程安全）。

记录用户对每条回答的 👍/👎 以及可选评论，用于效果评估与“问题库”分析。
"""
import sqlite3
import time
from pathlib import Path


class FeedbackStore:
    def __init__(self, path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                message_id TEXT,
                rating     TEXT,
                comment    TEXT,
                created_at REAL
            )
            """
        )
        self.conn.commit()

    def add(self, item: dict):
        self.conn.execute(
            "INSERT INTO feedback (session_id, message_id, rating, comment, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                item.get("session_id"),
                item.get("message_id"),
                item.get("rating"),
                item.get("comment"),
                time.time(),
            ),
        )
        self.conn.commit()

    def all(self):
        cur = self.conn.execute(
            "SELECT id, session_id, message_id, rating, comment, created_at "
            "FROM feedback ORDER BY id DESC"
        )
        cols = ("id", "session_id", "message_id", "rating", "comment", "created_at")
        return [dict(zip(cols, row)) for row in cur.fetchall()]
