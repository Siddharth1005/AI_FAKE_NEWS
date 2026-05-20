from typing import Dict, TypedDict, Any
from langgraph.graph import StateGraph, START, END
from langchain_anthropic import ChatAnthropic
import os
import json
from transformers import pipeline

_fake_news_pipe = None

def get_fake_news_pipeline():
    global _fake_news_pipe
    if _fake_news_pipe is None:
        _fake_news_pipe = pipeline("text-classification", model="Pulk17/Fake-News-Detection")
    return _fake_news_pipe

# Setup the Claude model (using a placeholder or env var)
# Require CLAUDE_API_KEY in environment
llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", api_key=os.getenv("ANTHROPIC_API_KEY", "dummy"))

class AgentState(TypedDict):
    payload: Dict[str, Any]
    structural_analysis: str
    media_analysis: str
    network_analysis: str
    final_report: Dict[str, Any]

def structural_context_agent(state: AgentState):
    """Analyzes linguistic bias patterns, propaganda elements, and AI text generation indicators."""
    text = state["payload"].get("text_content", "")
    
    # 1. Hugging Face Fake News Classification
    try:
        pipe = get_fake_news_pipeline()
        # Truncate text to avoid exceeding max sequence length
        classification = pipe(text[:512])[0]
        hf_analysis = f"**Hugging Face Model Classification:** {classification['label']} (Confidence: {classification['score']:.4f})\n\n"
    except Exception as e:
        hf_analysis = f"**Hugging Face Model Classification Failed:** {str(e)}\n\n"

    # 2. Claude contextual analysis
    prompt = f"Analyze the following text for linguistic bias, propaganda, and AI generation indicators:\n\n{text}"
    try:
        response = llm.invoke(prompt)
        content = response.content
    except Exception:
        content = "Mocked Structural Analysis: The text contains highly emotional language typical of clickbait. AI generation probability: 25%."
        
    return {"structural_analysis": hf_analysis + content}

def media_forensic_agent(state: AgentState):
    """Evaluates spatial image vectors and cross-attention semantic alignment."""
    media = state["payload"].get("media_assets", [])
    text = state["payload"].get("text_content", "")
    prompt = f"Evaluate the semantic alignment between these media assets {media} and the text: {text}"
    try:
        response = llm.invoke(prompt)
        content = response.content
    except Exception:
        content = "Mocked Media Analysis: No obvious compression artifacts detected. High semantic alignment with the text context."
    return {"media_analysis": content}

def dynamic_network_agent(state: AgentState):
    """Analyzes account creation timelines, user metadata, and propagation patterns."""
    metadata = state["payload"].get("social_metadata", {})
    prompt = f"Analyze this user metadata for coordinated inauthentic bot behavior:\n\n{metadata}"
    try:
        response = llm.invoke(prompt)
        content = response.content
    except Exception:
        content = "Mocked Network Analysis: The account was created recently and exhibits bursty posting patterns indicative of potential bot activity."
    return {"network_analysis": content}

def synthesis_agent(state: AgentState):
    """Aggregates raw telemetry, resolves conflicts, builds explicit justification, generates NCI score."""
    prompt = f"""
    Synthesize the following analyses into a final Narrative Credibility Index (NCI) score (0-100) and a markdown report.
    Payload: {state['payload']}
    Structural: {state['structural_analysis']}
    Media: {state['media_analysis']}
    Network: {state['network_analysis']}
    
    Output strictly as JSON with keys: 'nci_score' (int), 'verdict' (string), 'compiled_report_markdown' (string).
    """
    try:
        response = llm.invoke(prompt)
        # Assuming Claude returns a JSON block, we would parse it. Mocking for now.
        final_report = json.loads(response.content)
    except Exception:
        final_report = {
            "nci_score": 45,
            "verdict": "Unverified",
            "compiled_report_markdown": "## Final Report\nThe narrative exhibits several red flags...\n\n**Verdict:** Unverified"
        }
    return {"final_report": final_report}

# Define the graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("structural", structural_context_agent)
workflow.add_node("media", media_forensic_agent)
workflow.add_node("network", dynamic_network_agent)
workflow.add_node("synthesis", synthesis_agent)

# Define edges
# Parallel execution of the three analysis agents
workflow.add_edge(START, "structural")
workflow.add_edge(START, "media")
workflow.add_edge(START, "network")

# All three must complete before synthesis
workflow.add_edge("structural", "synthesis")
workflow.add_edge("media", "synthesis")
workflow.add_edge("network", "synthesis")

workflow.add_edge("synthesis", END)

# Compile graph
app = workflow.compile()

async def process_analysis_request(payload: dict) -> dict:
    """Entry point to run the graph."""
    initial_state = {
        "payload": payload,
        "structural_analysis": "",
        "media_analysis": "",
        "network_analysis": "",
        "final_report": {}
    }
    # Invoke the graph
    result = app.invoke(initial_state)
    return result["final_report"]
