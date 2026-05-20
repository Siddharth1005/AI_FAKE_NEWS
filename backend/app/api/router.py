from fastapi import APIRouter, HTTPException
from app.schemas.payload import IngestionPayload
from app.services.agents.graph import process_analysis_request
import uuid

router = APIRouter()

@router.post("/analyze")
async def analyze_payload(payload: IngestionPayload):
    """
    Ingest a payload and run it through the Trident Engine analysis pipeline.
    For this implementation, we run it synchronously to return the result directly to the UI.
    """
    try:
        # Convert Pydantic model to dict
        payload_dict = payload.model_dump()
        
        # Run the multi-agent synthesis
        result = await process_analysis_request(payload_dict)
        
        return {
            "request_id": str(uuid.uuid4()),
            "status": "success",
            "result": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
