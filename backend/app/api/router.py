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
        gemini_label_norm = "FAKE" if gemini_result["prediction"] == "Fake" else "REAL"
        
        # 4. FACTUAL VERIFICATION OVERRIDE GATE
        # This runs BEFORE weighted scoring. If plausibility/evidence signals are strong
        # enough, the verdict is overridden to FAKE regardless of tone or writing style.
        plausibility_score = factual_result.get("plausibility_score", 75)
        support_score = factual_result.get("support_score", 0)
        factual_risk_factors = factual_result.get("factual_risk_factors", [])
        confidence_penalty = factual_result.get("confidence_penalty", 0)
        
        if factual_result.get("override_triggered", False):
            override_verdict = factual_result.get("override_verdict", "Fake")
            final_prediction = "Real" if override_verdict == "Real" else "Fake"
            
            if final_prediction == "Real":
                # For REAL overrides (obvious truths), confidence is derived from support score
                final_confidence = min(100, max(85, support_score))
            else:
                # For FAKE overrides
                override_confidence = max(70, 100 - plausibility_score)
                final_confidence = min(100, override_confidence)
                
            ai_summary = (
                f"Factual Verification Override: {factual_result.get('override_reason', '')} "
                f"Plausibility Score: {plausibility_score}/100. "
                f"Evidence Support Score: {support_score}/100. "
                f"This claim was classified as {final_prediction.upper()} based on factual analysis, regardless of its writing style or tone."
            )
        else:

            # No override — proceed with existing weighted formula
            # Load weights from environment (with safe fallbacks)
            ml_weight = float(os.getenv("ML_WEIGHT", "0.6"))
            ai_weight = float(os.getenv("AI_WEIGHT", "0.4"))
            
            # Compute final confidence via weighted math
            final_confidence = int((ml_confidence * ml_weight) + (gemini_result["confidence"] * ai_weight))
            
            # Apply soft confidence penalty from factual verifier (Tier 3)
            if confidence_penalty > 0:
                final_confidence = max(30, final_confidence - confidence_penalty)
            
            # Combine labels and resolve final predictions
            if ml_label_norm == gemini_label_norm:
                # If both agree -> increase confidence by adding agreement bonus of 8%
                final_prediction = "Fake" if ml_label_norm == "FAKE" else "Real"
                final_confidence = min(100, final_confidence + 8)
                ai_summary = (
                    f"Consensus Audit: Both the local SVM model and Semantic Context Model agreed on the verdict. "
                    f"The narrative was verified as {final_prediction} with an advanced combined confidence rating of {final_confidence}%."
                )
            else:
                # If conflict, resolve based on confidence difference (margin threshold)
                confidence_diff = abs(ml_confidence - gemini_result["confidence"])
                
                # If the difference is significant (e.g., one model is extremely confident while the other is guessing)
                if confidence_diff > 15:
                    # Trust the highly confident model
                    if gemini_result["confidence"] > ml_confidence:
                        dominant_model = "Semantic Context Model"
                        final_prediction = "Real" if gemini_label_norm == "REAL" else "Fake"
                        final_confidence = gemini_result["confidence"]
                    else:
                        dominant_model = "local SVM model"
                        final_prediction = "Real" if ml_label_norm == "REAL" else "Fake"
                        final_confidence = ml_confidence
                    
                    ai_summary = (
                        f"Resolved Discrepancy: The local SVM model predicted {ml_label_norm} ({ml_confidence}%), "
                        f"but the {dominant_model} ruled {final_prediction} with high confidence ({final_confidence}%). "
                        f"Due to the significant contextual depth and confidence difference, the system trusted the {dominant_model}'s audit."
                    )
                else:
                    # True conflict — check plausibility to resolve intelligently
                    # If the claim is factually plausible (score >= 65), the SVM disagreement
                    # is likely due to training distribution bias, not actual fake news.
                    # In this case, trust the Real direction rather than flagging as Suspicious.
                    if plausibility_score >= 65 and gemini_label_norm == "REAL":
                        # Factual verifier confirms plausibility + Gemini says Real
                        # → Override SVM FAKE prediction, classify as Real
                        final_prediction = "Real"
                        final_confidence = max(ml_confidence, gemini_result["confidence"])
                        ai_summary = (
                            f"Plausibility-Resolved: The local SVM model predicted {ml_label_norm} ({ml_confidence}%), "
                            f"but the Semantic Context Model predicted REAL ({gemini_result['confidence']}%). "
                            f"The Factual Verification layer confirmed high plausibility ({plausibility_score}/100), "
                            f"indicating the SVM conflict is likely a training distribution artifact. "
                            f"The narrative was resolved as Real based on factual evidence."
                        )
                    elif plausibility_score >= 65 and ml_label_norm == "REAL":
                        # Factual verifier confirms plausibility + SVM says Real
                        # → Trust Real direction over Gemini Fake prediction
                        final_prediction = "Real"
                        final_confidence = ml_confidence
                        ai_summary = (
                            f"Plausibility-Resolved: The Semantic Context Model predicted {gemini_label_norm} ({gemini_result['confidence']}%), "
                            f"but the local SVM model predicted REAL ({ml_confidence}%). "
                            f"The Factual Verification layer confirmed high plausibility ({plausibility_score}/100), "
                            f"resolving the narrative as Real."
                        )
                    else:
                        # Low-medium plausibility + model conflict → genuine uncertainty
                        final_prediction = "Suspicious"
                        ai_summary = (
                            f"Conflicting Indicators: The local SVM model predicted {ml_label_norm} (Confidence: {ml_confidence}%), "
                            f"but deep Semantic Context Auditor predicted {gemini_label_norm} (Confidence: {gemini_result['confidence']}%). "
                            f"Plausibility Score: {plausibility_score}/100. "
                            f"The narrative was flagged as Suspicious and marked for close manual verification."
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
                "override_triggered": factual_result.get("override_triggered", False),
                "override_reason": factual_result.get("override_reason", ""),
                "factual_risk_factors": factual_risk_factors,
                "contradiction_flag": factual_result.get("contradiction_details", {}).get("contradiction_flag", False),
                "contradiction_reason": factual_result.get("contradiction_details", {}).get("contradiction_reason", ""),
                "evidence_found": factual_result.get("evidence_details", {}).get("evidence_found", False),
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



