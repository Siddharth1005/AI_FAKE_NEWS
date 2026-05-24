"""
factual_verifier.py — Strict Factual Verification Layer for Trident Engine

This module provides a pre-verdict factual plausibility gate that intercepts the
classification pipeline BEFORE the weighted confidence formula runs.

Components:
    1. Plausibility Engine       — regex/keyword patterns for impossibility detection
    2. Wikipedia Evidence Lookup — lightweight async Wikipedia API call
    3. Contradiction Detector    — curated fact-anchor contradiction check
    4. Override Rule Engine      — combines all signals into a hard FAKE override when warranted

This module does NOT use any ML model. It is entirely rule-based + Wikipedia API,
making it fast, offline-safe, and fully explainable.
"""

import re
import asyncio
import math
from typing import Dict, Any, List, Tuple

# ---------------------------------------------------------------------------
# 1. IMPOSSIBILITY PATTERN LIBRARY
# ---------------------------------------------------------------------------

# Each entry: (regex pattern, category label, severity 0–100)
# severity: how confident we are that this pattern signals impossibility
_IMPOSSIBILITY_PATTERNS: List[Tuple[str, str, int]] = [
    # --- Biological Impossibility ---
    (r"\bhumans?\b.{0,30}\bbreath(e|ing)?\b.{0,20}\bunderwater\b", "Biological Impossibility", 90),
    (r"\bpigeons?\b.{0,50}\bwi[-\s]?fi\b", "Technological Impossibility", 92),
    (r"\bbirds?\b.{0,40}\bbroadcast(ing)?\b.{0,30}\binternet\b", "Technological Impossibility", 88),
    (r"\banimals?\b.{0,40}\bperform(ing)?\b.{0,30}\bsurger(y|ies)\b", "Biological Impossibility", 85),
    (r"\btrees?\b.{0,40}\bthink(ing)?\b|trees?\b.{0,40}\bcommunicat(e|ing)\b.{0,20}\bwireless\b", "Biological Impossibility", 80),
    (r"\bdead\b.{0,30}\bcam(e|ing)?\s+back\s+to\s+life\b", "Scientific Impossibility", 88),
    (r"\bhumans?\b.{0,30}\bregrow\b.{0,30}\blimb\b", "Biological Impossibility", 82),
    (r"\bfish\b.{0,40}\bclimb(ing)?\b.{0,30}\btree(s)?\b", "Biological Impossibility", 85),
    (r"\bhuman\b.{0,30}\bphotosynthe(size|sis|tic)\b", "Biological Impossibility", 92),

    # --- Physical Impossibility ---
    (r"\bperpetual\s+motion\b", "Physical Impossibility", 95),
    (r"\bfaster\s+than\s+(the\s+)?light\b", "Physical Impossibility", 90),
    (r"\banti[-\s]?gravity\b.{0,30}\b(device|machine|engine|tech)\b", "Physical Impossibility", 85),
    (r"\btime\s+travel\b.{0,30}\b(achieved|invented|discovered|confirmed)\b", "Physical Impossibility", 88),
    (r"\binfinite\s+energy\b", "Physical Impossibility", 92),
    (r"\bdefies?\b.{0,20}\bgravity\b.{0,20}\b(permanently|always|naturally)\b", "Physical Impossibility", 86),

    # --- Technological Impossibility ---
    (r"\bplants?\b.{0,40}\bcharg(e|ing)\b.{0,30}\bsmartphone\b", "Technological Impossibility", 78),
    (r"\brock(s)?\b.{0,40}\bgenerat(e|ing)\b.{0,30}\belectricit(y|ies)\b", "Technological Impossibility", 82),
    (r"\bsand\b.{0,40}\bpow(er|ers|ering)\b.{0,30}\bcit(y|ies)\b", "Technological Impossibility", 80),
    (r"\bwifi\b.{0,40}\bdeliver(ed|ing|s)?\b.{0,30}\bpigeon\b", "Technological Impossibility", 92),
    (r"\bpigeon\b.{0,40}\bdeliver(ed|ing|s)?\b.{0,30}\bwifi\b", "Technological Impossibility", 92),
    (r"\bpigeon\b.{0,40}\btransmit(ting|s)?\b.{0,30}\b(signal|data|internet)\b", "Technological Impossibility", 92),

    # --- Exaggerated/Miraculous Medical Claims ---
    (r"\bcures?\b.{0,30}\ball\b.{0,30}\bcancer(s)?\b", "Exaggerated Medical Claim", 88),
    (r"\bcures?\b.{0,30}\b(every|all)\b.{0,30}\bdisease(s)?\b", "Exaggerated Medical Claim", 92),
    (r"\b100\s*%\s+effective\b.{0,30}\b(vaccine|drug|cure|treatment)\b", "Exaggerated Medical Claim", 85),
    (r"\binstantly\b.{0,30}\b(cure|heal|eliminate)\b.{0,30}\b(disease|cancer|virus)\b", "Exaggerated Medical Claim", 82),
    (r"\bsingle\s+(pill|dose|injection)\b.{0,30}\b(eliminates|destroys|cures)\b.{0,30}\b(cancer|hiv|aids)\b", "Exaggerated Medical Claim", 88),

    # --- Conspiracy / Implausible Control Claims ---
    (r"\bmicrochip(s|ped)?\b.{0,50}\b(vaccine(s)?|injection(s)?|blood)\b", "Conspiracy Claim", 90),
    (r"\b(vaccine(s)?|injection(s)?)\b.{0,50}\bcontain(s|ing)?\b.{0,30}\bmicrochip(s)?\b", "Conspiracy Claim", 90),
    (r"\b(vaccine(s)?|injection(s)?)\b.{0,50}\bhave\b.{0,30}\bmicrochip(s)?\b", "Conspiracy Claim", 90),
    (r"\bbill\s+gates\b.{0,50}\b(microchip|track|control|vaccine)\b", "Conspiracy Claim", 85),
    (r"\bgovernment\b.{0,40}\bcontrol(s|ling)?\b.{0,30}\bweather\b", "Conspiracy Claim", 82),
    (r"\b5g\b.{0,40}\b(spread(ing)?|caus(e|ing))\b.{0,20}\b(virus|covid|disease)\b", "Conspiracy Claim", 90),
    (r"\b5g\b.{0,60}\bcovid\b|\bcovid\b.{0,60}\b5g\b", "Conspiracy Claim", 85),
    (r"\bchip(s|ped)?\b.{0,40}\btrack(ing|ed)?\b.{0,30}\b(population|people|humans?)\b", "Conspiracy Claim", 82),
    (r"\bflat\s+earth\b.{0,30}\b(proven|confirmed|verified)\b", "Scientific Impossibility", 95),
]

# ---------------------------------------------------------------------------
# 2. COMMONSENSE FACT ANCHORS (for contradiction check)
# ---------------------------------------------------------------------------

_FACT_ANCHORS: List[Tuple[str, str]] = [
    # (claim_keyword_trigger, known_fact_contradiction)
    ("pigeon", "Pigeons are biological birds and cannot transmit or generate digital wireless signals like Wi-Fi."),
    ("bird", "Birds are biological organisms with no capacity to generate or transmit digital electromagnetic signals."),
    ("wi-fi", "Wi-Fi signals require electronic transceivers operating on 2.4GHz or 5GHz frequency bands; biological organisms cannot produce these."),
    ("breathe underwater", "Human lungs are not adapted for aquatic respiration; humans physically cannot breathe underwater without mechanical assistance."),
    ("perpetual motion", "The law of thermodynamics prohibits perpetual motion machines; they cannot exist."),
    ("faster than light", "According to Einstein's special theory of relativity, no object with mass can reach or exceed the speed of light."),
    ("time travel", "Time travel to the past is currently considered physically impossible under known physics."),
    ("microchip", "Vaccines and injections contain biological or chemical agents; they cannot contain functional electronic microchips due to extreme size and power constraints."),
    ("bill gates", "There is no credible evidence that Bill Gates has microchipped anyone through vaccines; this is a well-documented conspiracy theory."),
    ("5g virus", "Electromagnetic radio waves from 5G networks cannot carry or transmit biological viruses."),
    ("5g covid", "5G radio frequency technology has no mechanism to create or spread SARS-CoV-2 or any biological virus."),
    ("flat earth", "The Earth is an oblate spheroid; this is confirmed by satellite imagery, physics, and direct measurement."),
    ("regrow limb", "Humans cannot naturally regrow severed limbs; this capability exists only in a few species like axolotls."),
    ("human photosynthesis", "Human biology has no chloroplasts or any mechanism for converting sunlight into metabolic energy."),
]

# ---------------------------------------------------------------------------
# 3. SCIENTIFIC KEYWORD BOOSTERS (signals a claim is trying to sound scientific)
# ---------------------------------------------------------------------------

_SCIENTIFIC_FRAMING_KEYWORDS = [
    "researchers", "scientists", "study", "research", "experiment", "laboratory",
    "discovered", "proven", "confirms", "according to scientists", "new research",
    "breakthrough", "groundbreaking", "revolutionary", "experts say"
]

# ---------------------------------------------------------------------------
# 4. PLAUSIBILITY ENGINE
# ---------------------------------------------------------------------------

def compute_plausibility_score(text: str) -> Dict[str, Any]:
    """
    Analyzes the text for impossibility patterns and computes a plausibility score.
    
    Returns:
        plausibility_score (int): 0 (impossible) to 100 (highly plausible)
        matched_patterns (list): descriptions of matched impossibility patterns
        impossibility_type (str): the dominant category of impossibility found
        scientific_framing_detected (bool): whether the claim uses scientific language to sound credible
    """
    text_lower = text.lower()
    matched = []
    max_severity = 0
    dominant_type = None

    for pattern, category, severity in _IMPOSSIBILITY_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE):
            matched.append(f"{category}: matched pattern")
            if severity > max_severity:
                max_severity = severity
                dominant_type = category

    # Detect scientific-sounding framing (used to inflate false credibility)
    sci_framing = any(kw in text_lower for kw in _SCIENTIFIC_FRAMING_KEYWORDS)

    # Score calculation:
    # Base is 100 (fully plausible), subtract severity of worst matched pattern
    # If scientific framing is detected alongside an impossibility, add a slight penalty
    # because these claims deliberately exploit scientific language
    if max_severity > 0:
        penalty = max_severity
        if sci_framing:
            penalty = min(100, penalty + 5)  # Extra 5-point penalty for exploiting scientific framing
        plausibility_score = max(0, 100 - penalty)
    else:
        # No impossibility patterns matched; use length/complexity heuristic as soft floor
        plausibility_score = 70 if sci_framing else 75

    return {
        "plausibility_score": plausibility_score,
        "matched_patterns": matched,
        "impossibility_type": dominant_type,
        "scientific_framing_detected": sci_framing,
        "is_impossible_claim": max_severity >= 80,
    }

# ---------------------------------------------------------------------------
# 5. COMMONSENSE CONTRADICTION DETECTOR
# ---------------------------------------------------------------------------

def detect_contradiction(text: str) -> Dict[str, Any]:
    """
    Checks the claim against known real-world fact anchors.
    
    Returns:
        contradiction_flag (bool): True if a known contradiction is detected
        contradiction_reason (str): Human-readable explanation of the contradiction
    """
    text_lower = text.lower()
    for trigger_keyword, known_fact in _FACT_ANCHORS:
        if trigger_keyword.lower() in text_lower:
            # If the trigger keyword appears, check if the claim is making an unusual
            # association (not just mentioning the keyword naturally)
            # We look for action verbs nearby the keyword that suggest the impossible claim
            unusual_verbs = [
                "deliver", "transmit", "broadcast", "generate", "produce", "carry",
                "send", "emit", "power", "charge", "cure", "eliminat", "destroy",
                "breathe", "photosynth", "contain", "have", "inject", "implant",
                "insert", "spread", "cause", "regrow", "track", "control", "microchip"
            ]
            if any(v in text_lower for v in unusual_verbs):
                return {
                    "contradiction_flag": True,
                    "contradiction_reason": known_fact,
                }
    return {
        "contradiction_flag": False,
        "contradiction_reason": "",
    }

# ---------------------------------------------------------------------------
# 6. WIKIPEDIA EVIDENCE RETRIEVAL
# ---------------------------------------------------------------------------

async def retrieve_wikipedia_evidence(text: str, timeout_seconds: float = 3.5) -> Dict[str, Any]:
    """
    Asynchronously queries Wikipedia for supporting evidence for the claim.
    Extracts core noun phrases and searches Wikipedia for the most relevant article.
    
    Returns:
        evidence_found (bool)
        evidence_summary (str)
        support_score (int): 0–100 — how strongly Wikipedia supports the claim
        contradiction_in_evidence (bool): if Wikipedia summary contradicts the claim
    """
    try:
        # Run Wikipedia fetch in a thread pool to avoid blocking asyncio event loop
        loop = asyncio.get_event_loop()
        result = await asyncio.wait_for(
            loop.run_in_executor(None, _fetch_wikipedia_sync, text),
            timeout=timeout_seconds
        )
        return result
    except asyncio.TimeoutError:
        print(f"Wikipedia evidence retrieval timed out after {timeout_seconds}s. Treating as no evidence found.")
        return _no_evidence_response("Wikipedia lookup timed out.")
    except Exception as e:
        print(f"Wikipedia evidence retrieval error: {e}")
        return _no_evidence_response(str(e))


def _fetch_wikipedia_sync(text: str) -> Dict[str, Any]:
    """Synchronous Wikipedia lookup to be run inside a thread pool executor."""
    try:
        import wikipediaapi
    except ImportError:
        return _no_evidence_response("wikipedia-api package is not installed.")

    # Extract the most meaningful 2–4 word search phrase from the text
    search_phrase = _extract_search_phrase(text)
    if not search_phrase:
        return _no_evidence_response("Could not extract a meaningful search phrase.")

    wiki = wikipediaapi.Wikipedia(
        language="en",
        user_agent="TridentEngine/1.0 (Fake News Detector; contact@tridentengine.ai)"
    )

    page = wiki.page(search_phrase)

    if not page.exists():
        # Try a simpler query using just the first 3 words
        fallback = " ".join(text.split()[:3])
        page = wiki.page(fallback)

    if not page.exists():
        return _no_evidence_response(f"No Wikipedia article found for query: '{search_phrase}'")

    # Get summary (first 500 chars of the Wikipedia summary)
    summary = page.summary[:500] if page.summary else ""
    summary_lower = summary.lower()
    text_lower = text.lower()

    # Compute keyword overlap between claim and Wikipedia summary
    claim_keywords = set(re.findall(r'\b[a-z]{4,}\b', text_lower))
    summary_keywords = set(re.findall(r'\b[a-z]{4,}\b', summary_lower))
    
    # Remove stop words from keyword sets
    stop_words = {"this", "that", "with", "have", "from", "they", "been", "were",
                  "when", "what", "which", "will", "also", "into", "than", "then",
                  "some", "such", "more", "most", "other", "only", "very", "just"}
    claim_keywords -= stop_words
    summary_keywords -= stop_words

    if claim_keywords:
        overlap = len(claim_keywords & summary_keywords) / len(claim_keywords)
    else:
        overlap = 0.0

    # Check for contradiction indicators in Wikipedia evidence
    contradiction_signals = [
        "impossible", "disproven", "myth", "pseudoscience", "debunked",
        "hoax", "false", "incorrect", "not possible", "cannot", "no evidence",
        "contradicts", "refuted", "misconception"
    ]
    contradiction_in_wiki = any(sig in summary_lower for sig in contradiction_signals)

    # Support score: scale keyword overlap to 0–100
    # Penalize if contradiction signals found in Wikipedia
    raw_support = int(overlap * 100)
    if contradiction_in_wiki:
        raw_support = max(0, raw_support - 30)
    support_score = min(100, raw_support)

    return {
        "evidence_found": True,
        "evidence_summary": summary[:300] if summary else "",
        "support_score": support_score,
        "keyword_overlap": round(overlap, 3),
        "contradiction_in_evidence": contradiction_in_wiki,
        "wikipedia_title": page.title,
    }


def _extract_search_phrase(text: str) -> str:
    """Extract the most meaningful searchable phrase from a claim."""
    # Remove common stop words, keep content words
    stop = {"a", "an", "the", "is", "are", "was", "were", "be", "been",
            "have", "has", "had", "do", "does", "did", "will", "would",
            "could", "should", "may", "might", "shall", "can", "to", "of",
            "in", "on", "at", "by", "for", "with", "and", "or", "but",
            "that", "this", "it", "its", "they", "their", "them"}
    words = [w.strip(".,!?\"'") for w in text.split()]
    content_words = [w for w in words if w.lower() not in stop and len(w) > 2]
    # Return first 4 content words joined as search phrase
    return " ".join(content_words[:4]) if content_words else text[:40]


def _no_evidence_response(reason: str) -> Dict[str, Any]:
    """Returns a safe default when Wikipedia lookup fails."""
    return {
        "evidence_found": False,
        "evidence_summary": "",
        "support_score": 0,
        "keyword_overlap": 0.0,
        "contradiction_in_evidence": False,
        "wikipedia_title": "",
        "reason": reason,
    }

# ---------------------------------------------------------------------------
# 7. OVERRIDE RULE ENGINE
# ---------------------------------------------------------------------------

def apply_override_rules(
    plausibility_result: Dict[str, Any],
    evidence_result: Dict[str, Any],
    contradiction_result: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Combines all factual signals and determines whether a hard FAKE override should
    be triggered, bypassing the weighted ML+AI scoring formula.

    Override Tier 1 (Hard FAKE): All three danger signals must fire:
        - plausibility_score < 30
        - support_score < 30
        - contradiction_flag == True

    Override Tier 2 (Strong FAKE): Two danger signals with no evidence:
        - plausibility_score < 40
        - support_score < 20
        - is_impossible_claim == True

    Override Tier 3 (Weak FAKE nudge): Applied via confidence penalty only:
        - plausibility_score < 55
        - evidence_found == False
        → Reduces final_confidence by 15 (handled in router.py)

    Returns:
        override_triggered (bool): Whether the hard verdict override fires
        override_verdict (str): "Fake" | None
        override_reason (str): Explanation string for the ai_summary field
        plausibility_score (int): Passed through for frontend rendering
        support_score (int): Passed through
        confidence_penalty (int): Penalty to apply to final_confidence (0 if override triggered)
        factual_risk_factors (list): Risk factor strings to surface in frontend
    """
    plausibility_score = plausibility_result.get("plausibility_score", 75)
    support_score = evidence_result.get("support_score", 0)
    evidence_found = evidence_result.get("evidence_found", False)
    contradiction_flag = contradiction_result.get("contradiction_flag", False)
    contradiction_reason = contradiction_result.get("contradiction_reason", "")
    is_impossible = plausibility_result.get("is_impossible_claim", False)
    impossibility_type = plausibility_result.get("impossibility_type", "")
    sci_framing = plausibility_result.get("scientific_framing_detected", False)
    matched_patterns = plausibility_result.get("matched_patterns", [])
    wiki_contradiction = evidence_result.get("contradiction_in_evidence", False)

    factual_risk_factors = []

    if matched_patterns:
        factual_risk_factors.append(f"Detected {impossibility_type or 'impossibility pattern'} in claim content")
    if not evidence_found:
        factual_risk_factors.append("No supporting evidence found in Wikipedia or known databases")
    elif support_score < 30:
        factual_risk_factors.append(f"Very low evidence support score ({support_score}%) from Wikipedia")
    if contradiction_flag:
        factual_risk_factors.append(f"Commonsense contradiction detected: {contradiction_reason[:80]}")
    if sci_framing and is_impossible:
        factual_risk_factors.append("Scientific framing used to disguise an implausible claim")
    if wiki_contradiction:
        factual_risk_factors.append("Wikipedia evidence contains contradictory information about this claim")

    # --- Tier 0: Hard REAL Override (Obvious Truths) ---
    # If the entity is verified on Wikipedia, the relationship is verified (support_score >= 70),
    # and no contradiction, impossibility patterns, or wiki contradictions are triggered:
    if evidence_found and support_score >= 70 and not contradiction_flag and plausibility_score >= 70 and not wiki_contradiction:
        return {
            "override_triggered": True,
            "override_verdict": "Real",
            "override_reason": (
                f"Factual Override: This claim was verified as REAL. "
                f"Wikipedia evidence supports the assertion (Support score: {support_score}/100) "
                f"with high semantic plausibility ({plausibility_score}/100) and no contradiction flags."
            ),
            "plausibility_score": plausibility_score,
            "support_score": support_score,
            "confidence_penalty": 0,
            "factual_risk_factors": [],
        }

    # --- Tier 1: Hard FAKE Override ---
    if plausibility_score < 30 and support_score < 30 and contradiction_flag:

        return {
            "override_triggered": True,
            "override_verdict": "Fake",
            "override_reason": (
                f"Factual Override: This claim was classified as FAKE due to overwhelming factual evidence. "
                f"Plausibility score: {plausibility_score}/100. "
                f"Evidence support score: {support_score}/100. "
                f"{f'Contradiction detected — {contradiction_reason}' if contradiction_reason else ''}"
            ).strip(),
            "plausibility_score": plausibility_score,
            "support_score": support_score,
            "confidence_penalty": 0,
            "factual_risk_factors": factual_risk_factors,
        }

    # --- Tier 2: Strong FAKE Override ---
    if is_impossible and plausibility_score < 40 and support_score < 20:
        return {
            "override_triggered": True,
            "override_verdict": "Fake",
            "override_reason": (
                f"Factual Override: Claim identified as scientifically or physically impossible ({impossibility_type}). "
                f"Plausibility: {plausibility_score}/100. No credible supporting evidence found."
            ),
            "plausibility_score": plausibility_score,
            "support_score": support_score,
            "confidence_penalty": 0,
            "factual_risk_factors": factual_risk_factors,
        }

    # --- Tier 3: Soft Confidence Penalty (no verdict override) ---
    confidence_penalty = 0
    if plausibility_score < 55 and not evidence_found:
        confidence_penalty = 15
    elif plausibility_score < 65 and support_score < 25:
        confidence_penalty = 10

    return {
        "override_triggered": False,
        "override_verdict": None,
        "override_reason": "",
        "plausibility_score": plausibility_score,
        "support_score": support_score,
        "confidence_penalty": confidence_penalty,
        "factual_risk_factors": factual_risk_factors,
    }

# ---------------------------------------------------------------------------
# 8. MAIN ENTRY POINT — called by router.py
# ---------------------------------------------------------------------------

async def check_factual_plausibility(text: str) -> Dict[str, Any]:
    """
    Main async entry point for the factual verification layer.
    Runs plausibility check and contradiction detection synchronously (fast),
    then fetches Wikipedia evidence asynchronously with a timeout.
    
    Returns a combined dict for use in router.py override logic.
    """
    # Step 1: Fast synchronous checks (no I/O)
    plausibility_result = compute_plausibility_score(text)
    contradiction_result = detect_contradiction(text)

    # Step 2: Async Wikipedia evidence retrieval (with 3.5s timeout)
    evidence_result = await retrieve_wikipedia_evidence(text, timeout_seconds=3.5)

    # Step 3: Apply override rules and produce final verdict signal
    override_result = apply_override_rules(plausibility_result, evidence_result, contradiction_result)

    # Bundle everything into a single response dict for router.py
    return {
        **override_result,
        "plausibility_details": plausibility_result,
        "evidence_details": evidence_result,
        "contradiction_details": contradiction_result,
    }
