"""Job tracking database. SQLite for dev — swap DATABASE_URL for Postgres in prod."""
from datetime import datetime
from sqlalchemy import create_engine, Column, String, Integer, Float, Text, DateTime, JSON
from sqlalchemy.orm import declarative_base, sessionmaker, Session

from app.config import settings

engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False} if settings.database_url.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class Job(Base):
    __tablename__ = "jobs"

    job_id = Column(String, primary_key=True)
    status = Column(String, nullable=False, default="pending")  # pending | processing | done | failed
    file_path = Column(String, nullable=False)
    mime_type = Column(String)
    size_bytes = Column(Integer)
    original_filename = Column(String)

    language = Column(String)
    duration_seconds = Column(Float)
    transcript_text = Column(Text)
    segments = Column(JSON)  # list of {start, end, text}

    error_message = Column(Text)
    retry_count = Column(Integer, default=0)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_session() -> Session:
    return SessionLocal()
