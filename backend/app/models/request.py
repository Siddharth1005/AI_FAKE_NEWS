import uuid
from sqlalchemy import Column, String, DateTime, Enum as SAEnum, Integer, ForeignKey, Text, JSON
from sqlalchemy.dialects.postgresql import UUID, JSONB
from datetime import datetime
import enum
from .base import Base

class RequestStatus(enum.Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

class AnalysisRequest(Base):
    __tablename__ = "analysis_requests"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=True)
    status = Column(SAEnum(RequestStatus), default=RequestStatus.PENDING, nullable=False)
    platform_origin = Column(String, nullable=True)
    raw_payload = Column(JSON, nullable=False)
    nci_score = Column(Integer, nullable=True)
    verdict = Column(String, nullable=True)
    compiled_report = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
