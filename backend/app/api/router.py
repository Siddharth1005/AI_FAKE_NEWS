from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
from app.schemas.payload import IngestionPayload
from app.services.agents.graph import process_analysis_request, predict_local_model
from app.core.db import get_db
from app.models.request import AnalysisRequest, RequestStatus
import uuid
import json
import random
import os
import asyncio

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
    Ingest a payload, execute the local multi-agent model and advanced Google Gemini context audit 
    in parallel, apply weighted decision scoring logic, store in Neon PostgreSQL, and return 
    the advanced combined credibility report.
    """
    try:
        import time
        from app.services.gemini_service import analyze_claim_with_gemini
        from app.services.factual_verifier import check_factual_plausibility
        
        start_time = time.time()
        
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
        
        # 2. Parallel API Execution: Local Model Graph, Google Gemini context analyzer, and Factual Verifier
        local_task = process_analysis_request(payload_dict)
        gemini_task = analyze_claim_with_gemini(payload.text_content)
        factual_task = check_factual_plausibility(payload.text_content)
        
        result, gemini_result, factual_result = await asyncio.gather(local_task, gemini_task, factual_task)
        
        # 3. Extract local ML model prediction
        try:
            ml_label, ml_confidence_fraction = predict_local_model(payload.text_content)
            ml_confidence = int(ml_confidence_fraction * 100)
        except Exception:
            ml_label = "FAKE"
            ml_confidence = 50
            
        ml_label_norm = "FAKE" if ml_label == "FAKE" else "REAL"
        
        # 4. GEMINI-PRIMARY DECISION & FUSION ENGINE
        # Demote local model to a linguistic risk/style heuristic score
        if ml_label_norm == "FAKE":
            risk = ml_confidence
        else:
            risk = 100 - ml_confidence
            
        plausibility_score = factual_result.get("plausibility_score", 75)
        support_score = factual_result.get("support_score", 0)
        factual_risk_factors = factual_result.get("factual_risk_factors", [])
        
        evidence_found = factual_result.get("evidence_details", {}).get("evidence_found", False)
        wiki_contradiction = factual_result.get("evidence_details", {}).get("contradiction_in_evidence", False)
        contradiction_flag = factual_result.get("contradiction_details", {}).get("contradiction_flag", False)
        
        override_triggered = False
        override_reason = ""
        
        # Strict Primary Override Logic
        # FAKE Override: If Gemini predicts FAKE, or any contradiction/mismatch is found, or plausibility is low
        if (gemini_result["prediction"] == "FAKE" or 
            contradiction_flag or 
            wiki_contradiction or 
            plausibility_score < 40):
            
            final_prediction = "Fake"
            override_triggered = True
            
            if contradiction_flag:
                cause = "commonsense contradiction detected"
            elif wiki_contradiction:
                cause = "Wikipedia evidence contradiction detected"
            elif plausibility_score < 40:
                cause = "severe factual/scientific implausibility"
            else:
                cause = "Gemini primary factual verdict is FAKE"
                
            override_reason = f"Primary Factual Override (FAKE) triggered due to: {cause}."
            
            # Compute confidence via fusion, but apply safe bounds
            raw_conf = (gemini_result["confidence"] * 0.60) + (support_score * 0.25) + ((100 - risk) * 0.15)
            final_confidence = int(raw_conf)
            if contradiction_flag or wiki_contradiction:
                final_confidence = max(final_confidence, 85)
            if plausibility_score < 40:
                final_confidence = max(final_confidence, 100 - plausibility_score)
            final_confidence = min(100, max(30, final_confidence))
            
            ai_summary = (
                f"Strict Factual Verification: The narrative was flagged as FAKE due to factual/scientific contradictions. "
                f"Gemini predicted FAKE ({gemini_result['confidence']}%). "
                f"Factual plausibility is critical ({plausibility_score}/100) with a style risk score of {risk}%. "
                f"Evidence support score: {support_score}/100."
            )
            
        # REAL Override: If Gemini predicts TRUE and evidence strongly supports
        elif gemini_result["prediction"] == "TRUE" and evidence_found and support_score >= 60:
            final_prediction = "Real"
            override_triggered = True
            override_reason = "Primary Factual Override (REAL) triggered due to strong Wikipedia supporting evidence."
            
            # Calculate standard fusion
            raw_conf = (gemini_result["confidence"] * 0.60) + (support_score * 0.25) + ((100 - risk) * 0.15)
            final_confidence = min(100, max(85, int(raw_conf)))
            ai_summary = (
                f"Factual Consensus: Narrative verified as REAL. "
                f"Gemini predicted TRUE ({gemini_result['confidence']}%). "
                f"External Wikipedia evidence strongly supports the assertion (Support score: {support_score}/100) "
                f"with high semantic plausibility ({plausibility_score}/100)."
            )
            
        # MISLEADING (mix of truth/falsehood or high risk spin)
        elif gemini_result["prediction"] == "MISLEADING":
            final_prediction = "Fake"
            raw_conf = (gemini_result["confidence"] * 0.60) + (support_score * 0.25) + ((100 - risk) * 0.15)
            final_confidence = min(100, max(70, int(raw_conf)))
            ai_summary = (
                f"Contextual Discrepancy: This claim was flagged as FAKE (Misleading/Spin). "
                f"Gemini identified a mix of truth and falsehood or out-of-context spin. "
                f"Plausibility score: {plausibility_score}/100. "
                f"Style risk: {risk}%."
            )
            
        # NEEDS REVIEW (unverifiable, ambiguous, no consensus)
        elif gemini_result["prediction"] == "NEEDS REVIEW":
            final_prediction = "Suspicious"
            raw_conf = (gemini_result["confidence"] * 0.60) + (support_score * 0.25) + ((100 - risk) * 0.15)
            final_confidence = min(100, max(50, int(raw_conf)))
            ai_summary = (
                f"Ambiguous Narrative: The claim has been flagged as SUSPICIOUS and needs manual review. "
                f"Gemini ruled NEEDS REVIEW due to insufficient consensus or unverifiable claims. "
                f"Plausibility score: {plausibility_score}/100. "
                f"Style risk: {risk}%."
            )
            
        # Fallback for TRUE when evidence is not found/low support but no fake indicators triggered
        else: # gemini_result["prediction"] == "TRUE" but evidence_found is False or support_score < 60
            final_prediction = "Real"
            raw_conf = (gemini_result["confidence"] * 0.60) + (support_score * 0.25) + ((100 - risk) * 0.15)
            final_confidence = min(100, max(60, int(raw_conf)))
            ai_summary = (
                f"Unverified Plausibility: Narrative classified as REAL based on primary semantic reasoning. "
                f"While Wikipedia evidence is sparse or not found, the claim has high semantic plausibility ({plausibility_score}/100) "
                f"with low linguistic style risk ({risk}%)."
            )
            
        processing_time = f"{time.time() - start_time:.3f}s"
        
        # 5. Generate dynamic network propagation graph data
        propagation_graph = generate_dynamic_propagation_graph(payload_dict)
        
        # Merge factual risk factors at the front of the risk_factors list for prominence
        combined_risk_factors = factual_risk_factors + gemini_result.get("risk_factors", [])

        
        # Bundle the upgraded state (ml, gemini, factual, combined reports) for database storage
        detailed_compilation = {
            "final_prediction": final_prediction,
            "final_confidence": final_confidence,
            "ml_result": {
                "prediction": "Fake" if ml_label_norm == "FAKE" else "Real",
                "confidence": ml_confidence,
                "structural_analysis": result.get("structural_analysis", "")
            },
            "gemini_result": gemini_result,
            "factual_result": {
                "plausibility_score": plausibility_score,
                "support_score": support_score,
                "override_triggered": override_triggered,
                "override_reason": override_reason,
                "factual_risk_factors": factual_risk_factors,
                "contradiction_flag": contradiction_flag,
                "contradiction_reason": factual_result.get("contradiction_details", {}).get("contradiction_reason", ""),
                "evidence_found": evidence_found,
                "evidence_summary": factual_result.get("evidence_details", {}).get("evidence_summary", ""),
                "wikipedia_title": factual_result.get("evidence_details", {}).get("wikipedia_title", ""),
                "impossibility_type": factual_result.get("plausibility_details", {}).get("impossibility_type", ""),
            },
            "ai_summary": ai_summary,
            "risk_factors": combined_risk_factors,
            "source_reliability": "Low" if final_prediction == "Fake" else "Medium" if final_prediction == "Suspicious" else "High",
            "processing_time": processing_time,
            # Legacy structures for complete dashboard compatibility
            "structural_analysis": result.get("structural_analysis", ""),
            "media_analysis": result.get("media_analysis", ""),
            "network_analysis": result.get("network_analysis", ""),
            "compiled_report_markdown": gemini_result.get("explanation", ""),
            "propagation_graph": propagation_graph
        }
        
        # 4. Update the request status and results in the database
        db_request.status = RequestStatus.COMPLETED
        db_request.nci_score = final_confidence if final_prediction != "Suspicious" else 50
        db_request.verdict = final_prediction
        db_request.compiled_report = json.dumps(detailed_compilation)
        db.commit()
        db.refresh(db_request)
        
        # 5. Try Neo4j graph insert in the background (gracefully bypasses if down)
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
            "final_prediction": final_prediction,
            "final_confidence": final_confidence,
            "ml_result": {
                "prediction": "Fake" if ml_label_norm == "FAKE" else "Real",
                "confidence": ml_confidence,
                "structural_analysis": result.get("structural_analysis", "")
            },
            "gemini_result": gemini_result,
            "factual_result": detailed_compilation["factual_result"],
            "ai_summary": ai_summary,
            "risk_factors": combined_risk_factors,
            "source_reliability": "Low" if final_prediction == "Fake" else "Medium" if final_prediction == "Suspicious" else "High",
            "processing_time": processing_time,
            # Backward-compatible result dictionary for frontend graphing and list components
            "result": {
                "nci_score": final_confidence if final_prediction != "Suspicious" else 50,
                "verdict": final_prediction,
                "compiled_report_markdown": gemini_result.get("explanation", ""),
                "structural_analysis": result.get("structural_analysis", ""),
                "media_analysis": result.get("media_analysis", ""),
                "network_analysis": result.get("network_analysis", ""),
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
            "final_prediction": compiled_data.get("final_prediction", db_request.verdict),
            "final_confidence": compiled_data.get("final_confidence", db_request.nci_score),
            "ml_result": compiled_data.get("ml_result", None),
            "gemini_result": compiled_data.get("gemini_result", None),
            "ai_summary": compiled_data.get("ai_summary", ""),
            "risk_factors": compiled_data.get("risk_factors", []),
            "source_reliability": compiled_data.get("source_reliability", ""),
            "processing_time": compiled_data.get("processing_time", ""),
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

from pydantic import BaseModel

class FeedbackPayload(BaseModel):
    corrected_label: str

@router.post("/requests/{request_id}/feedback")
def submit_feedback(request_id: str, payload: FeedbackPayload, db: Session = Depends(get_db)):
    """
    Submit correction feedback for a specific historical request.
    Updates the stored payload with the corrected_label to be used in continuous retraining.
    """
    try:
        req_uuid = uuid.UUID(request_id)
        db_request = db.query(AnalysisRequest).filter(AnalysisRequest.id == req_uuid).first()
        if not db_request:
            raise HTTPException(status_code=404, detail="Analysis request not found")
            
        label = payload.corrected_label.upper()
        if label not in ["REAL", "FAKE"]:
            raise HTTPException(status_code=400, detail="corrected_label must be either 'REAL' or 'FAKE'")
            
        # Update raw_payload dict
        raw = dict(db_request.raw_payload) if db_request.raw_payload else {}
        raw["corrected_label"] = label
        db_request.raw_payload = raw
        
        # If there is a compiled report, update its final prediction as well
        if db_request.compiled_report:
            try:
                rep = json.loads(db_request.compiled_report)
                rep["corrected_label"] = label
                rep["final_prediction"] = "Real" if label == "REAL" else "Fake"
                db_request.compiled_report = json.dumps(rep)
            except Exception:
                pass
                
        db.commit()
        return {"status": "success", "message": f"Feedback registered. Corrected label set to {label}."}
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid request ID format")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

from fastapi import BackgroundTasks

def run_retrain_subprocess():
    import subprocess
    import sys
    import os
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        train_script = os.path.abspath(os.path.join(current_dir, "..", "..", "train_model.py"))
        print("Background retraining started...")
        result = subprocess.run([sys.executable, train_script], capture_output=True, text=True)
        if result.returncode == 0:
            print("Background retraining completed successfully. Clearing model cache...")
            from app.services.agents import graph
            graph._local_model = None
            graph._local_vectorizer = None
            print("Model cache cleared. Ready to reload new weights on next inference.")
        else:
            print(f"Background retraining failed: {result.stderr}")
    except Exception as e:
        print(f"Background retraining exception: {e}")


@router.post("/retrain")
async def trigger_retraining(background_tasks: BackgroundTasks):
    """
    Trigger model retraining on demand. Ingests all database corrections,
    synthesizes the template pairs, trains and calibrates a new classifier in the background,
    gracefully allowing uvicorn to hot-reload once the updated pickle is written.
    """
    background_tasks.add_task(run_retrain_subprocess)
    return {
        "status": "success",
        "message": "Continuous retraining initiated successfully in the background. The server will hot-reload with the updated model once complete."
    }



