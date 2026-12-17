import json
import re
from typing import List, Dict, Any
import fitz
from openai import OpenAI

DEFAULT_EVAL_MODEL = "anthropic/claude-haiku-5.5"

def openrouter_client(api_key: str) -> OpenAI:
    return OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "Answer Auditor"
        }
    )

def extract_pdf_lines(pdf_bytes: bytes) -> List[Dict[str, str]]:
    """Extract page-aware text lines from a PDF, preserving stable source references."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    rows = []
    for page_index, page in enumerate(doc):
        text = page.get_text("text", sort=True)
        for line_no, raw in enumerate(text.splitlines(), 1):
            line = re.sub(r"\s+", " ", raw).strip()
            if line:
                rows.append({
                    "source_id": f"P{page_index + 1}-L{line_no}",
                    "page": str(page_index + 1),
                    "text": line
                })
    return rows

def _chat_json(client: OpenAI, model: str, system: str, user: str, max_tokens: int = 3000) -> Dict[str, Any]:
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]
    )
    content = response.choices[0].message.content or "{}"
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        # Defensive fallback for providers that wrap JSON in markdown.
        match = re.search(r"\{.*\}", content, flags=re.S)
        if not match:
            raise ValueError(f"Model did not return valid JSON: {content[:500]}")
        return json.loads(match.group(0))

def extract_claims(client: OpenAI, answer: str, question: str, model: str) -> List[str]:
    system = """
You are a precise fact-checking preparation assistant.
Break the supplied AI answer into atomic, independently verifiable factual claims.
Keep numbers, units, dates, comparisons, entities and qualifiers intact.
Do not add facts, assumptions, interpretations or external knowledge.
Do not include greetings, opinions, or vague promotional language unless it contains a factual assertion.
A sentence containing multiple facts should become multiple claims.
Return JSON only: {"claims": ["claim 1", "claim 2"]}.
"""
    payload = _chat_json(client, model, system, f"Customer question:\n{question}\n\nAI answer:\n{answer}")
    claims = payload.get("claims", [])
    if not isinstance(claims, list):
        raise ValueError("Claim extraction response did not contain a claims list.")
    return [str(x).strip() for x in claims if str(x).strip()]

def _tokenize(text: str):
    return set(re.findall(r"[a-zA-Z0-9₹.%]+", text.lower()))


def retrieve_evidence(claim, source_lines, top_k=14):
    """Retrieve matching evidence together with financial table headers."""
    claim_tokens = _tokenize(claim)

    scored = []

    for row in source_lines:
        line_tokens = _tokenize(row["text"])
        overlap = len(claim_tokens & line_tokens)

        claim_nums = {
            t for t in claim_tokens if any(ch.isdigit() for ch in t)
        }
        num_overlap = len(claim_nums & line_tokens)

        score = overlap + 2.5 * num_overlap

        if score > 0:
            scored.append((score, row))

    scored.sort(key=lambda x: x[0], reverse=True)

    selected = [row for _, row in scored[:top_k]]

    # Preserve table headings from pages containing selected evidence.
    selected_pages = {row["page"] for row in selected}

    for row in source_lines:
        if row["page"] not in selected_pages:
            continue

        text = row["text"].lower()

        is_table_header = (
            "particulars" in text
            and ("q2 fy27" in text or "h1 fy27" in text)
        )

        if is_table_header and row not in selected:
            selected.append(row)

    # Sort by original document order.
    selected.sort(
        key=lambda x: (
            int(x["page"]),
            int(x["source_id"].split("-L")[1])
        )
    )

    return selected


def verify_claim(client: OpenAI, claim: str, evidence: List[Dict[str, str]], evaluation_model: str):
    system = """
You are the claim-verification engine for a financial-results answer auditor.
You MUST assess the claim using ONLY the provided company-source lines. Do not use prior knowledge,
web knowledge, assumptions, or arithmetic that is not justified by the source.

Allowed verdicts:
- "Correct": the source directly supports every material part of the claim.
- "Wrong": the source directly contradicts at least one material part of the claim.
- "Can't verify": the source does not contain enough information to establish whether the claim is true or false.

Rules:
1. Exact numbers, units, periods, entities, and comparisons matter.
2. A partially wrong compound claim is "Wrong"; explain which part conflicts.
3. Missing evidence is "Can't verify", not "Wrong".
4. Do not infer causes or management commentary unless the source explicitly states them.
5. Cite only source IDs present in the supplied evidence. Quote the exact line text without rewriting it.
6. If the claim says a value increased/decreased, check the correct comparison period and calculate only if both values are present.
7. A claim that changes "under construction" to "started production" is Wrong if the source explicitly says under construction / future expected start.
Return JSON only:
{
 "verdict": "Correct | Wrong | Can't verify",
 "explanation": "short, plain-language reason",
 "evidence": [{"source_id": "P1-L1", "text": "exact line text from source"}],
 "caveat": "optional limitation or empty string"
}
"""
    evidence_text = "\n".join(f"{x['source_id']}: {x['text']}" for x in evidence)
    user = f"CLAIM TO CHECK:\n{claim}\n\nRETRIEVED SOURCE LINES:\n{evidence_text or '[No matching source lines retrieved]'}"
    result = _chat_json(client, evaluation_model, system, user, max_tokens=1800)
    verdict = result.get("verdict", "Can't verify")
    if verdict not in {"Correct", "Wrong", "Can't verify"}:
        verdict = "Can't verify"
    valid_ids = {x["source_id"]: x["text"] for x in evidence}
    cleaned_evidence = []
    for ev in result.get("evidence", []):
        sid = ev.get("source_id")
        if sid in valid_ids:
            # Always display the actual extracted source line, not a model paraphrase.
            cleaned_evidence.append({"source_id": sid, "text": valid_ids[sid]})
    return {
        "claim": claim,
        "verdict": verdict,
        "explanation": str(result.get("explanation", "")),
        "evidence": cleaned_evidence,
        "caveat": str(result.get("caveat", ""))
    }

def audit_answer(api_key: str, question: str, answer: str, source_lines: List[Dict[str, str]],
                 evaluation_model: str = DEFAULT_EVAL_MODEL):
    client = openrouter_client(api_key)
    # The required assessment model handles every LLM operation:
    # claim extraction AND final claim verification.
    claims = extract_claims(client, answer, question, evaluation_model)
    if not claims:
        raise ValueError("No factual claims were extracted from the answer.")
    results = []
    for claim in claims:
        evidence = retrieve_evidence(claim, source_lines)
        results.append(verify_claim(client, claim, evidence, evaluation_model))
    return results

def build_summary(results):
    counts = {"Correct": 0, "Wrong": 0, "Can't verify": 0}
    for item in results:
        verdict = item.get("verdict", "Can't verify")
        counts[verdict] = counts.get(verdict, 0) + 1
    return {
        "total": len(results),
        "correct": counts["Correct"],
        "wrong": counts["Wrong"],
        "unverified": counts["Can't verify"]
    }
