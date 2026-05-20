from pydantic import BaseModel
from typing import Dict, Any

class AgentInsight(BaseModel):
    agent_name: str
    findings: str
    confidence_score: float
    raw_data: Dict[str, Any]

class FinalReport(BaseModel):
    request_id: str
    nci_score: int # Narrative Credibility Index (0-100)
    verdict: str # e.g., "Credible", "Unverified", "High-Risk"
    compiled_report_markdown: str
    agent_insights: list[AgentInsight]
