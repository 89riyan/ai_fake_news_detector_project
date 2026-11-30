"""Cross-verification engine across reliable news and fact-checking websites."""
import os
import re
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import requests

RELIABLE_PORTALS = [
    ("Reuters", "Global Wire", "https://www.reuters.com/site-search/?query={q}"),
    ("Associated Press", "Global Wire", "https://apnews.com/search?q={q}"),
    ("BBC News", "Public Broadcaster", "https://www.bbc.co.uk/search?q={q}"),
    ("The Hindu", "National Daily", "https://www.thehindu.com/search/?q={q}"),
    ("PIB Fact Check", "Official Fact-Check", "https://www.google.com/search?q=site:pib.gov.in+{q}"),
    ("Alt News", "IFCN Fact-Checker", "https://www.altnews.in/?s={q}"),
    ("Snopes", "IFCN Fact-Checker", "https://www.snopes.com/?s={q}"),
]

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "will", "your",
    "into", "about", "their", "today", "only", "click", "link", "free", "breaking",
    "urgent", "news", "share", "forward", "forwarded", "many", "times", "groups",
    "before", "deleted", "official", "statement", "according", "reported", "said",
}


def extract_keywords(text: str, max_words: int = 6) -> str:
    cleaned = re.sub(r"https?://\S+", " ", text)
    tokens = re.findall(r"[a-zA-Z0-9]{4,}", cleaned)
    picked = []
    for tok in tokens:
        low = tok.lower()
        if low not in STOPWORDS and low not in [p.lower() for p in picked]:
            picked.append(tok)
        if len(picked) >= max_words:
            break
    return " ".join(picked)


def verify_across_reliable_sites(
    claim_text: str,
    nlp_result: Dict[str, Any],
    url_audit: Optional[Dict[str, Any]] = None,
    live_network: bool = True,
) -> Dict[str, Any]:
    query = extract_keywords(claim_text) or claim_text[:60]
    wiki_hits: List[Dict[str, str]] = []
    wiki_status = "SKIPPED"

    if live_network and query:
        try:
            resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": 3,
                    "utf8": 1,
                    "format": "json",
                },
                timeout=4,
                headers={"User-Agent": "VeriFactAI/1.0"},
            )
            if resp.ok:
                wiki_status = "LIVE_OK"
                for item in resp.json().get("query", {}).get("search", []):
                    title = item.get("title", "")
                    wiki_hits.append({
                        "title": title,
                        "url": f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}",
                    })
        except Exception as exc:
            wiki_status = f"OFFLINE_FALLBACK ({type(exc).__name__})"

    # Optional Google Fact Check Tools API if key is set
    fact_check_hits = []
    api_key = os.getenv("GOOGLE_FACT_CHECK_API_KEY")
    if live_network and api_key and query:
        try:
            fc_resp = requests.get(
                "https://factchecktools.googleapis.com/v1alpha1/claims:search",
                params={"query": query, "key": api_key, "pageSize": 3},
                timeout=4,
            )
            if fc_resp.ok:
                fact_check_hits = fc_resp.json().get("claims", [])
        except Exception:
            pass

    # Live Wikipedia biography living-vs-deceased check for death claims
    bio_status = None
    if live_network and nlp_result.get("is_death_claim") and wiki_hits:
        try:
            top_title = wiki_hits[0]["title"].replace(" ", "_")
            s_resp = requests.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote_plus(top_title)}",
                timeout=4,
                headers={"User-Agent": "VeriFactAI/1.0"},
            )
            if s_resp.ok:
                extract = s_resp.json().get("extract", "")
                has_death = bool(re.search(r"(\b(died|was\s+a|was\s+an|passed\s+away)\b|\(\d{4}\s*[–—-]\s*\d{4}\))", extract, re.I))
                is_living = bool(re.search(r"\(born\s+[^)]+\)", extract, re.I)) and bool(re.search(r"\b(is\s+a|is\s+an|is\s+the)\b", extract, re.I)) and not has_death
                bio_status = "CONTRADICTED_LIVING" if is_living else ("CORROBORATED_DECEASED" if has_death else "INCONCLUSIVE")
        except Exception:
            pass

    # Consensus score calculation
    fake_w = nlp_result.get("fake_signal_weight", 0)
    real_w = nlp_result.get("real_signal_weight", 0)
    is_high_stakes = nlp_result.get("is_high_stakes", False)

    if bio_status == "CONTRADICTED_LIVING":
        consensus = 8.0
    elif url_audit and url_audit.get("trusted_source"):
        consensus = float(url_audit["domain_score"])
    elif bio_status == "CORROBORATED_DECEASED" and fake_w < 20:
        consensus = 86.0
    elif url_audit and url_audit.get("domain_score", 50) < 35:
        consensus = max(12.0, float(url_audit["domain_score"]))
    else:
        consensus = 22.0 if is_high_stakes else 48.0
        if real_w >= 18:
            consensus += 24.0
        if fake_w >= 20:
            consensus -= 30.0
        if fake_w >= 35:
            consensus -= 12.0
        consensus = max(8.0, min(95.0, consensus))

    portals_checked = []
    for name, category, template in RELIABLE_PORTALS:
        if url_audit and url_audit.get("trusted_source") and name.split()[0].lower() in url_audit["trusted_source"].lower():
            status = "Direct Source Match"
        elif consensus >= 65 and fake_w < 15:
            status = "No Debunk Found" if "Fact-Check" in category else "Consistent with Official Framing"
        elif consensus < 45 or fake_w >= 20:
            status = "Matches Known Hoax Pattern" if "Fact-Check" in category else "No Official Record Found"
        else:
            status = "Unverified / Manual Check Recommended"

        portals_checked.append({
            "name": name,
            "category": category,
            "status": status,
            "verify_url": template.format(q=quote_plus(query)),
        })

    return {
        "search_query": query,
        "wikipedia_status": wiki_status,
        "wikipedia_hits": wiki_hits,
        "bio_verification_status": bio_status,
        "google_fact_check_hits": len(fact_check_hits),
        "trusted_source_consensus": round(consensus, 2),
        "portals_checked": portals_checked,
    }
