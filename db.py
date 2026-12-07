"""
MySQL 数据层（SQLAlchemy 2.0）。

三张表：
  users                  —— 账号（用户名 / 密码哈希 / 角色 / 禁用标记）
  conversation_sessions  —— 会话（绑定 owner_id，实现多租户隔离）
  messages               —— 历史消息（绑定 owner_id + session_id）

所有“读他人数据”的入口都在 legal_service / auth 里以 owner_id 过滤，
因此即使管理员也无法读取其他用户的历史记录。
"""
from datetime import datetime, timezone

from sqlalchemy import (
    create_engine, Column, Integer, String, Boolean, Text, ForeignKey, DateTime,
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

import config as cfg

Base = declarative_base()


def _now():
    return datetime.now(timezone.utc)


# ----------------------------- ORM 模型 -----------------------------
class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    email = Column(String(128), nullable=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(16), nullable=False, default="user")  # 'admin' | 'user'
    disabled = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, nullable=False, default=_now)

    sessions = relationship(
        "ConversationSession", back_populates="owner", cascade="all, delete-orphan"
    )


class ConversationSession(Base):
    __tablename__ = "conversation_sessions"

    id = Column(String(40), primary_key=True)  # uuid
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    title = Column(String(200), nullable=False, default="新对话")
    message_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, nullable=False, default=_now)
    updated_at = Column(DateTime, nullable=False, default=_now)

    owner = relationship("User", back_populates="sessions")
    messages = relationship(
        "Message", back_populates="session", cascade="all, delete-orphan",
        order_by="Message.seq",
    )


class Message(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(40), ForeignKey("conversation_sessions.id"), nullable=False, index=True)
    owner_id = Column(Integer, nullable=False, index=True)
    seq = Column(Integer, nullable=False, default=0)
    role = Column(String(16), nullable=False)
    content = Column(Text, nullable=False, default="")
    sources = Column(Text, nullable=True)        # JSON 字符串
    citations = Column(Text, nullable=True)      # JSON 字符串
    is_refusal = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, nullable=False, default=_now)

    session = relationship("ConversationSession", back_populates="messages")


# ----------------------------- 引擎 / 会话工厂 -----------------------------
def _make_url(database: str) -> str:
    return (
        f"mysql+pymysql://{cfg.MYSQL_USER}:{cfg.MYSQL_PASSWORD}"
        f"@{cfg.MYSQL_HOST}:{cfg.MYSQL_PORT}/{database}?charset=utf8mb4"
    )


def _ensure_database():
    """若目标库不存在则创建（仅建库，不影响已有数据）。"""
    root_engine = create_engine(_make_url(cfg.MYSQL_ROOT_DB), pool_pre_ping=True)
    with root_engine.connect() as conn:
        conn.execute(__import__("sqlalchemy").text(
            f"CREATE DATABASE IF NOT EXISTS `{cfg.MYSQL_DB}` "
            f"CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        ))
        conn.commit()
    root_engine.dispose()


engine = None
SessionLocal = None


def init_db():
    """建库、建表、种子管理员。幂等，可重复调用。"""
    global engine, SessionLocal
    _ensure_database()
    engine = create_engine(_make_url(cfg.MYSQL_DB), pool_pre_ping=True, future=True)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, future=True)
    Base.metadata.create_all(engine)
    _seed_admin()
    return engine


def _seed_admin():
    from auth import hash_password
    db = SessionLocal()
    try:
        if db.query(User).count() == 0:
            db.add(User(
                username=cfg.ADMIN_USERNAME,
                email=cfg.ADMIN_EMAIL,
                password_hash=hash_password(cfg.ADMIN_PASSWORD),
                role="admin",
                disabled=False,
            ))
            db.commit()
    finally:
        db.close()


def get_db():
    """FastAPI 依赖：提供请求级 DB 会话。"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
