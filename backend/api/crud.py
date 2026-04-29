"""
Opérations CRUD pour la base de données.
"""
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from api.database import AnalysisRecord, GenerationRecord
from api.schemas import StatsResponse


async def create_analysis(db: AsyncSession, data: dict) -> AnalysisRecord:
    record = AnalysisRecord(**data)
    db.add(record)
    await db.flush()
    await db.refresh(record)
    return record


async def get_analyses(db: AsyncSession, limit: int = 20, offset: int = 0):
    result = await db.execute(
        select(AnalysisRecord)
        .order_by(AnalysisRecord.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    return result.scalars().all()


async def create_generation(db: AsyncSession, data: dict) -> GenerationRecord:
    record = GenerationRecord(**data)
    db.add(record)
    await db.flush()
    await db.refresh(record)
    return record


async def get_stats(db: AsyncSession) -> StatsResponse:
    total = await db.scalar(select(func.count()).select_from(AnalysisRecord)) or 0
    fakes = await db.scalar(
        select(func.count()).select_from(AnalysisRecord).where(AnalysisRecord.is_fake == True)
    ) or 0
    avg_conf = await db.scalar(select(func.avg(AnalysisRecord.confidence))) or 0.0
    avg_time = await db.scalar(select(func.avg(AnalysisRecord.processing_time))) or 0.0
    total_gen = await db.scalar(select(func.count()).select_from(GenerationRecord)) or 0

    return StatsResponse(
        total_analyses=total,
        total_fakes_detected=fakes,
        total_real_detected=total - fakes,
        fake_percentage=round((fakes / total * 100) if total > 0 else 0, 1),
        avg_confidence=round(avg_conf, 3),
        avg_processing_time=round(avg_time, 3),
        total_generated=total_gen,
    )