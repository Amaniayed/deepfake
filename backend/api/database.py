"""
Configuration SQLAlchemy async + modèles de tables.
"""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, Text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from config import settings


engine = create_async_engine(settings.DATABASE_URL, echo=settings.DEBUG)
AsyncSessionLocal = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class AnalysisRecord(Base):
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, index=True)
    audio_id = Column(String(36), unique=True, index=True)
    filename = Column(String(255))
    is_fake = Column(Boolean)
    confidence = Column(Float)
    fake_score = Column(Float)
    real_score = Column(Float)
    duration = Column(Float, default=0.0)
    processing_time = Column(Float, default=0.0)
    features = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class GenerationRecord(Base):
    __tablename__ = "generations"

    id = Column(Integer, primary_key=True, index=True)
    gen_id = Column(String(36), unique=True, index=True)
    text = Column(Text)
    language = Column(String(10), default="fr")
    model_used = Column(String(100))
    duration = Column(Float, default=0.0)
    output_path = Column(String(500))
    created_at = Column(DateTime, default=datetime.utcnow)


async def get_db():
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
