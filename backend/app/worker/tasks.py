import asyncio
from .celery_app import celery_app
from app.services.agents.graph import process_analysis_request

@celery_app.task(bind=True, name="process_payload")
def process_payload_task(self, request_id: str, payload: dict):
    """
    Async task that orchestrates the LangGraph evaluation pipeline.
    """
    try:
        # In a real app, you would fetch the AnalysisRequest from the DB
        # and update its status to PROCESSING.
        
        # Run the async LangGraph workflow
        result = asyncio.run(process_analysis_request(payload))
        
        # Here we would update the AnalysisRequest in the DB with the final NCI score
        # and compiled report, setting status to COMPLETED.
        
        return {"status": "success", "request_id": request_id, "result": result}
    except Exception as e:
        # Update AnalysisRequest status to FAILED
        return {"status": "error", "request_id": request_id, "error": str(e)}
