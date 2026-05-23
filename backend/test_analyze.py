import asyncio
import json
import uuid
from app.core.db import SessionLocal
from app.models.request import AnalysisRequest, RequestStatus
from app.services.agents.graph import process_analysis_request
from app.models.user import User
from datetime import datetime

async def test():
    db = SessionLocal()
    payload_dict = {
        "text_content": "Verification claim test",
        "social_metadata": {
            "platform": "Twitter",
            "author_username": "suspicious_bot09",
            "author_id": "suspicious_bot09_uuid",
            "post_id": "post_test123",
            "created_at": datetime.utcnow().isoformat(),
            "followers_count": 45
        }
    }
    
    print("Step 1: Inserting initial request...")
    try:
        db_request = AnalysisRequest(
            status=RequestStatus.PROCESSING,
            platform_origin="Twitter",
            raw_payload=payload_dict
        )
        db.add(db_request)
        db.commit()
        db.refresh(db_request)
        print(f"Insertion successful! ID: {db_request.id}")
    except Exception as e:
        print("ERROR in Step 1:")
        import traceback
        traceback.print_exc()
        db.rollback()
        return

    print("\nStep 2: Processing multi-agent analysis...")
    try:
        result = await process_analysis_request(payload_dict)
        print(f"Analysis successful! Result: {result}")
    except Exception as e:
        print("ERROR in Step 2:")
        import traceback
        traceback.print_exc()
        return

    print("\nStep 3: Saving results to database...")
    try:
        final_report = result.get("final_report", {})
        nci_score = final_report.get("nci_score", 50)
        verdict = final_report.get("verdict", "Unverified")
        
        detailed_compilation = {
            "structural_analysis": result.get("structural_analysis", ""),
            "media_analysis": result.get("media_analysis", ""),
            "network_analysis": result.get("network_analysis", ""),
            "compiled_report_markdown": final_report.get("compiled_report_markdown", ""),
            "propagation_graph": {"nodes": [], "links": []}
        }
        
        db_request.status = RequestStatus.COMPLETED
        db_request.nci_score = nci_score
        db_request.verdict = verdict
        db_request.compiled_report = json.dumps(detailed_compilation)
        db.commit()
        print("Update successful!")
    except Exception as e:
        print("ERROR in Step 3:")
        import traceback
        traceback.print_exc()
        db.rollback()

if __name__ == "__main__":
    asyncio.run(test())
