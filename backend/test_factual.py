"""Quick offline test of the factual_verifier module — no API server needed."""
import asyncio
import sys
sys.path.insert(0, ".")

from app.services.factual_verifier import (
    compute_plausibility_score,
    detect_contradiction,
    apply_override_rules,
)

TEST_CLAIMS = [
    ("Sun rises in the East direction", True),   # should be REAL
    ("Researchers train pigeons to deliver Wi-Fi signals", False),  # should be FAKE
    ("Humans can breathe underwater naturally", False),  # should be FAKE
    ("India successfully launched Chandrayaan-3 to Moon", True),  # should be REAL
    ("COVID-19 vaccines contain microchips by Bill Gates", False),  # should be FAKE
    ("Scientists discover perpetual motion machine", False),  # should be FAKE
]

print("=" * 70)
print("FACTUAL VERIFIER — OFFLINE UNIT TEST")
print("=" * 70)

all_pass = True
for claim, expected_real in TEST_CLAIMS:
    plausibility = compute_plausibility_score(claim)
    contradiction = detect_contradiction(claim)
    
    # Simulate no-evidence scenario (Wikipedia not called here)
    mock_evidence = {
        "evidence_found": False,
        "support_score": 0,
        "contradiction_in_evidence": False,
    }
    
    override = apply_override_rules(plausibility, mock_evidence, contradiction)
    
    # Determine verdict from override
    if override["override_triggered"]:
        verdict = "FAKE"
    else:
        verdict = "REAL"  # Default when no strong signal

    expected = "REAL" if expected_real else "FAKE"
    status = "[PASS]" if verdict == expected else "[FAIL]"
    if verdict != expected:
        all_pass = False

    print(f"\nClaim: \"{claim[:60]}\"")
    print(f"  Plausibility Score  : {plausibility['plausibility_score']}/100")
    print(f"  Impossibility Type  : {plausibility.get('impossibility_type', 'None')}")
    print(f"  Contradiction Flag  : {contradiction['contradiction_flag']}")
    print(f"  Override Triggered  : {override['override_triggered']}")
    print(f"  Factual Risk Factors: {override.get('factual_risk_factors', [])}")
    print(f"  Expected: {expected}  |  Got: {verdict}  |  {status}")

print("\n" + "=" * 70)
print(f"RESULT: {'ALL TESTS PASSED' if all_pass else 'SOME TESTS FAILED'}")
print("=" * 70)
