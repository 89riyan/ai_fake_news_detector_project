"""URL scraper, metadata extractor, and domain reputation auditor."""
import re
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

import requests
from bs4 import BeautifulSoup

TRUSTED_DOMAINS = {
    "reuters.com": ("Reuters", "Global Wire", 96),
    "apnews.com": ("Associated Press", "Global Wire", 96),
    "bbc.com": ("BBC News", "Public Broadcaster", 93),
    "bbc.co.uk": ("BBC News", "Public Broadcaster", 93),
    "thehindu.com": ("The Hindu", "National Daily", 90),
    "indianexpress.com": ("The Indian Express", "National Daily", 89),
    "pib.gov.in": ("PIB Fact Check / Govt of India", "Official Government", 97),
    "isro.gov.in": ("ISRO Official", "Official Agency", 98),
    "rbi.org.in": ("Reserve Bank of India", "Central Bank", 98),
    "who.int": ("World Health Organization", "Global Health Authority", 96),
    "altnews.in": ("Alt News", "IFCN Fact-Checker", 94),
    "boomlive.in": ("BOOM FactCheck", "IFCN Fact-Checker", 93),
    "snopes.com": ("Snopes", "IFCN Fact-Checker", 94),
    "politifact.com": ("PolitiFact", "IFCN Fact-Checker", 93),
    "factcheck.org": ("FactCheck.org", "IFCN Fact-Checker", 94),
    "nature.com": ("Nature", "Peer-Reviewed Journal", 97),
    "nasa.gov": ("NASA", "Official Agency", 98),
    "ndtv.com": ("NDTV", "National News", 88),
    "ndtvprofit.com": ("NDTV Profit", "National Business News", 88),
    "ptinews.com": ("Press Trust of India", "National Wire", 93),
    "timesofindia.indiatimes.com": ("The Times of India", "National Daily", 86),
    "hindustantimes.com": ("Hindustan Times", "National Daily", 87),
    "indiatoday.in": ("India Today", "National News", 85),
    "livemint.com": ("Mint", "National Business Daily", 89),
    "economictimes.indiatimes.com": ("The Economic Times", "National Business Daily", 88),
    "deccanherald.com": ("Deccan Herald", "National Daily", 88),
    "theprint.in": ("ThePrint", "Digital News", 85),
    "scroll.in": ("Scroll.in", "Digital News", 84),
    "news18.com": ("News18", "National News", 82),
    "business-standard.com": ("Business Standard", "National Business Daily", 89),
    "theguardian.com": ("The Guardian", "Global News", 91),
    "nytimes.com": ("The New York Times", "Global News", 92),
    "cnn.com": ("CNN", "Global News", 86),
    "aljazeera.com": ("Al Jazeera", "Global News", 88),
    "npr.org": ("NPR", "Public Broadcaster", 92),
}

SUSPICIOUS_TLDS = (".xyz", ".top", ".click", ".loan", ".gq", ".tk", ".ml", ".cf", ".buzz")
URL_SHORTENERS = ("bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "rb.gy", "cutt.ly")


def analyze_url(raw_url: str, fetch_live: bool = True, timeout: int = 5) -> Dict[str, Any]:
    url = raw_url.strip()
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url

    parsed = urlparse(url)
    if not parsed.netloc:
        return {"valid": False, "error": "Invalid URL format", "url": raw_url}

    debug_notes = []
    # Unwrap Google / Facebook / AMP redirect wrappers
    raw_host = parsed.netloc.lower().split(":")[0]
    if raw_host.startswith("www."):
        raw_host = raw_host[4:]
    if (raw_host in ("google.com", "google.co.in") or raw_host.endswith(".google.com")) and parsed.path.startswith("/url"):
        qs = parse_qs(parsed.query)
        inner = (qs.get("q") or qs.get("url") or [None])[0]
        if inner and re.match(r"^https?://", inner, re.I):
            debug_notes.append(f"Unwrapped Google redirect wrapper -> {inner}")
            url = inner
            parsed = urlparse(url)
    elif raw_host in ("l.facebook.com", "lm.facebook.com"):
        qs = parse_qs(parsed.query)
        inner = (qs.get("u") or [None])[0]
        if inner and re.match(r"^https?://", inner, re.I):
            debug_notes.append(f"Unwrapped Facebook redirect wrapper -> {inner}")
            url = inner
            parsed = urlparse(url)

    host = parsed.netloc.lower().split(":")[0]
    if host.startswith("www."):
        host = host[4:]

    is_https = parsed.scheme.lower() == "https"
    trusted_match = next((d for d in TRUSTED_DOMAINS if host == d or host.endswith("." + d)), None)
    is_shortener = any(host == s or host.endswith("." + s) for s in URL_SHORTENERS)
    has_suspicious_tld = any(host.endswith(tld) for tld in SUSPICIOUS_TLDS)
    if trusted_match:
        name, tier, domain_score = TRUSTED_DOMAINS[trusted_match]
        debug_notes.append(f"Matched trusted registry: {name} ({tier})")
    else:
        domain_score = 50
        if not is_https:
            domain_score -= 18
            debug_notes.append("Insecure HTTP protocol (missing HTTPS)")
        if has_suspicious_tld:
            domain_score -= 28
            debug_notes.append(f"High-risk TLD detected on {host}")
        if is_shortener:
            domain_score -= 20
            debug_notes.append(f"URL shortener detected ({host})")
        if host.count("-") >= 2:
            domain_score -= 14
            debug_notes.append("Multiple hyphens in domain name (spoofing risk)")
        if re.search(r"(govt|pm-yojana|free|bonus|viral|breaking)", host, re.I) and not host.endswith((".gov.in", ".gov")):
            domain_score -= 22
            debug_notes.append("Potential official/government domain spoofing")

    domain_score = max(5, min(98, domain_score))
    slug_text = re.sub(r"[/_\-]+", " ", parsed.path).strip()

    extracted_title = ""
    extracted_body = ""
    fetch_status = "SKIPPED"

    if fetch_live:
        try:
            resp = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "VeriFactAI-Bot/1.0 (+https://example.org/verifact)"},
            )
            fetch_status = f"HTTP_{resp.status_code}"
            if resp.ok and "text/html" in resp.headers.get("Content-Type", ""):
                soup = BeautifulSoup(resp.text, "html.parser")
                if soup.title and soup.title.string:
                    extracted_title = soup.title.string.strip()
                paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
                extracted_body = " ".join(paragraphs[:8])[:1500]
        except Exception as exc:
            fetch_status = f"UNREACHABLE ({type(exc).__name__})"

    combined_text = " ".join(part for part in [extracted_title, extracted_body] if part).strip() or slug_text or host

    return {
        "valid": True,
        "url": url,
        "host": host,
        "is_https": is_https,
        "trusted_source": TRUSTED_DOMAINS[trusted_match][0] if trusted_match else None,
        "domain_score": domain_score,
        "fetch_status": fetch_status,
        "extracted_title": extracted_title,
        "extracted_text": combined_text,
        "debug_notes": debug_notes,
    }
