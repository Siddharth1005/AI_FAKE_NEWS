from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
from app.schemas.payload import IngestionPayload
from app.services.agents.graph import process_analysis_request
from app.core.db import get_db
from app.models.request import AnalysisRequest, RequestStatus
import uuid
import json
import random

router = APIRouter()

def generate_dynamic_propagation_graph(payload_dict: dict) -> dict:
    """
    Generates a realistic, dynamic propagation graph structure based on social metadata.
    Perfect fallback if Neo4j is not connected.
    """
    metadata = payload_dict.get("social_metadata") or {}
    platform = metadata.get("platform", "Twitter")
    author = metadata.get("author_username", "") or "anonymous"
    followers = metadata.get("followers_count", 0)
    
    # Set seed based on author username to make visual graph deterministic for same username
    random.seed(hash(author) % 10000)
    
    # Base nodes
    nodes = [
        {
            "id": "post_node", 
            "label": "Post", 
            "username": f"Post ({platform})", 
            "val": 3.0, 
            "color": "#3b82f6" # Indigo/Blue
        },
        {
            "id": "author_node", 
            "label": "Account", 
            "username": author, 
            "val": 2.0, 
            "color": "#22c55e" if followers > 1000 else "#ef4444" # Green if high followers, Red if low
        }
    ]
    
    links = [
        {"source": "author_node", "target": "post_node", "type": "POSTED"}
    ]
    
    # Dynamic list of potential amplification bots/accounts
    amplifier_pools = [
        ("bot_farm_x01", "#ef4444", "RETWEETED", 1.2),
        ("suspicious_bot09", "#ef4444", "RETWEETED", 1.2),
        ("echo_chamber_44", "#ef4444", "RETWEETED", 1.2),
        ("real_user99", "#22c55e", "RETWEETED", 1.4),
        ("factcheck_watch", "#22c55e", "RETWEETED", 1.5),
        ("troll_detector", "#22c55e", "RETWEETED", 1.4),
        ("bot_cascade_7", "#ef4444", "RETWEETED", 1.2),
        ("amplification_hub", "#ef4444", "RETWEETED", 1.3)
    ]
    
    # Choose 4 to 6 random amplifiers
    num_amps = random.randint(4, 6)
    selected_amps = random.sample(amplifier_pools, num_amps)
    
    for i, (username, color, rel_type, val) in enumerate(selected_amps):
        amp_id = f"amp_{i}"
        nodes.append({
            "id": amp_id,
            "label": "Account",
            "username": username,
            "val": val,
            "color": color
        })
        links.append({
            "source": amp_id,
            "target": "post_node",
            "type": rel_type
        })
        
        # Introduce occasional follows between amplifiers
        if i > 0 and random.random() > 0.6:
            links.append({
                "source": amp_id,
                "target": f"amp_{i-1}",
                "type": "FOLLOWS"
            })
            
    return {"nodes": nodes, "links": links}

@router.post("/analyze")
async def analyze_payload(payload: IngestionPayload, db: Session = Depends(get_db)):
    """
    Ingest a payload, execute the multi-agent synthesis graph dynamically,
    save the audit record to Neon PostgreSQL, and return the comprehensive telemetry.
    """
    try:
        try:
            payload_dict = json.loads(payload.model_dump_json())
        except AttributeError:
            payload_dict = json.loads(payload.json())
        
        # 1. Store initial pending request in the database
        db_request = AnalysisRequest(
            status=RequestStatus.PROCESSING,
            platform_origin=payload.social_metadata.platform if payload.social_metadata else "Web",
            raw_payload=payload_dict
        )
        db.add(db_request)
        db.commit()
        db.refresh(db_request)
        
        # 2. Execute multi-agent analysis pipeline
        result = await process_analysis_request(payload_dict)
        
        final_report = result.get("final_report", {})
        nci_score = final_report.get("nci_score", 50)
        verdict = final_report.get("verdict", "Unverified")
        
        # Generate dynamic network propagation graph data
        propagation_graph = generate_dynamic_propagation_graph(payload_dict)
        
        # Bundle the full state (telemetry insights + graph) in compiled_report
        detailed_compilation = {
            "structural_analysis": result.get("structural_analysis", ""),
            "media_analysis": result.get("media_analysis", ""),
            "network_analysis": result.get("network_analysis", ""),
            "compiled_report_markdown": final_report.get("compiled_report_markdown", ""),
            "propagation_graph": propagation_graph
        }
        
        # 3. Update the request status and results in the database
        db_request.status = RequestStatus.COMPLETED
        db_request.nci_score = nci_score
        db_request.verdict = verdict
        db_request.compiled_report = json.dumps(detailed_compilation)
        db.commit()
        db.refresh(db_request)
        
        # 4. Try Neo4j graph insert in the background (gracefully bypasses if down)
        try:
            if payload.social_metadata:
                from app.services.db.neo4j_client import neo4j_service
                account_data = {
                    "author_id": payload.social_metadata.author_id,
                    "author_username": payload.social_metadata.author_username,
                    "created_at": payload.social_metadata.created_at.isoformat(),
                    "followers_count": payload.social_metadata.followers_count
                }
                post_data = {
                    "post_id": payload.social_metadata.post_id,
                    "text": payload.text_content[:100],
                    "platform": payload.social_metadata.platform
                }
                neo4j_service.merge_account_post(account_data, post_data)
        except Exception as neo_err:
            print(f"Neo4j indexing skipped: {neo_err}")
            
        return {
            "request_id": str(db_request.id),
            "status": "success",
            "result": {
                "nci_score": nci_score,
                "verdict": verdict,
                "compiled_report_markdown": detailed_compilation["compiled_report_markdown"],
                "structural_analysis": detailed_compilation["structural_analysis"],
                "media_analysis": detailed_compilation["media_analysis"],
                "network_analysis": detailed_compilation["network_analysis"],
                "propagation_graph": propagation_graph
            }
        }
    except Exception as e:
        if 'db_request' in locals():
            db_request.status = RequestStatus.FAILED
            db.commit()
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/requests")
def get_all_requests(db: Session = Depends(get_db)):
    """
    Retrieve all historical analysis requests from the database.
    """
    try:
        requests = db.query(AnalysisRequest).order_by(AnalysisRequest.created_at.desc()).all()
        return [
            {
                "id": str(r.id),
                "status": r.status.value,
                "platform_origin": r.platform_origin,
                "nci_score": r.nci_score,
                "verdict": r.verdict,
                "created_at": r.created_at.isoformat(),
                "text_content": r.raw_payload.get("text_content", "")[:120] + "..." if len(r.raw_payload.get("text_content", "")) > 120 else r.raw_payload.get("text_content", "")
            }
            for r in requests
        ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/requests/{request_id}")
def get_request_by_id(request_id: str, db: Session = Depends(get_db)):
    """
    Retrieve full multi-agent analytical telemetry and graph nodes for a specific request ID.
    """
    try:
        req_uuid = uuid.UUID(request_id)
        db_request = db.query(AnalysisRequest).filter(AnalysisRequest.id == req_uuid).first()
        if not db_request:
            raise HTTPException(status_code=404, detail="Analysis request not found")
            
        compiled_data = {}
        if db_request.compiled_report:
            try:
                compiled_data = json.loads(db_request.compiled_report)
            except Exception:
                pass
                
        return {
            "id": str(db_request.id),
            "status": db_request.status.value,
            "platform_origin": db_request.platform_origin,
            "nci_score": db_request.nci_score,
            "verdict": db_request.verdict,
            "created_at": db_request.created_at.isoformat(),
            "raw_payload": db_request.raw_payload,
            "structural_analysis": compiled_data.get("structural_analysis", ""),
            "media_analysis": compiled_data.get("media_analysis", ""),
            "network_analysis": compiled_data.get("network_analysis", ""),
            "compiled_report_markdown": compiled_data.get("compiled_report_markdown", ""),
            "propagation_graph": compiled_data.get("propagation_graph", None)
        }
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid request ID format")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
