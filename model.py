"""NLP + Ensemble ML Fake News Classifier (scikit-learn with pure-NumPy fallback)."""
import csv
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

FAKE_PATTERNS = [
    (re.compile(r"\b(forward(ed)?\s+(to\s+\d+|many\s+times|immediately)|share\s+before\s+(it\s+is\s+)?deleted)\b", re.I), 22, "WhatsApp chain-forward urgency trigger"),
    (re.compile(r"\b(100%\s*(guaranteed|proven|free|cure|working)|miracle\s+cure|doctors\s+hate|big\s+pharma\s+hides)\b", re.I), 20, "Unverified miracle/conspiracy health claim"),
    (re.compile(r"\b(free\s+(rs\.?|₹|\$)\s*\d+|free\s+mobile\s+recharge|govt\s+giving\s+free|click\s+this\s+link\s+now)\b", re.I), 24, "Phishing / fake government giveaway lure"),
    (re.compile(r"\b(breaking!!+|urgent!!+|shocking!!+|exposed!!+|media\s+won't\s+show)\b", re.I), 16, "Sensationalist clickbait framing"),
    (re.compile(r"\b(unesco\s+(declared|awarded)|nasa\s+(confirmed|recorded)\s+.*diwali|2000\s+rupee\s+note\s+.*chip)\b", re.I), 28, "Matches known debunked viral hoax"),
    (re.compile(r"\b(whatsapp\s+(will\s+start\s+charging|turning\s+blue)|three\s+red\s+ticks|recording\s+all\s+whatsapp\s+calls)\b", re.I), 25, "Known WhatsApp viral misinformation trope"),
    (re.compile(r"\b(midnight\s+deadline|offer\s+valid\s+today\s+only|send\s+to\s+\d+\s+groups)\b", re.I), 18, "Artificial urgency / viral amplification bait"),
]

REAL_PATTERNS = [
    (re.compile(r"\b(according\s+to|official\s+statement|press\s+release|spokesperson\s+said|confirmed\s+by|data\s+released\s+by)\b", re.I), 14, "Standard journalistic attribution"),
    (re.compile(r"\b(reuters|associated\s+press|bbc|the\s+hindu|pib|isro|rbi|world\s+health\s+organization|ministry\s+of|supreme\s+court|nasa)\b", re.I), 15, "References verifiable institutional source"),
    (re.compile(r"\b(peer-reviewed|published\s+in|report\s+dated|fiscal\s+year|telemetry|monetary\s+policy)\b", re.I), 10, "Measured, factual domain terminology"),
]


class _NumpyNaiveBayesFallback:
    """Lightweight TF-IDF-weighted Naive Bayes fallback when scikit-learn is not installed."""
    def __init__(self):
        self.vocab: Dict[str, int] = {}
        self.real_counts = Counter()
        self.fake_counts = Counter()
        self.real_total = 0
        self.fake_total = 0

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-zA-Z0-9]{2,}", text.lower())

    def fit(self, texts: List[str], labels: List[int]) -> None:
        for txt, lbl in zip(texts, labels):
            toks = self._tokenize(txt)
            for t in toks:
                if t not in self.vocab:
                    self.vocab[t] = len(self.vocab)
                if lbl == 1:
                    self.real_counts[t] += 1
                    self.real_total += 1
                else:
                    self.fake_counts[t] += 1
                    self.fake_total += 1

    def predict_real_proba(self, text: str) -> float:
        toks = self._tokenize(text)
        v_size = max(1, len(self.vocab))
        log_real = 0.0
        log_fake = 0.0
        for t in toks:
            log_real += math.log((self.real_counts[t] + 1.0) / (self.real_total + v_size))
            log_fake += math.log((self.fake_counts[t] + 1.0) / (self.fake_total + v_size))
        diff = max(-20.0, min(20.0, log_real - log_fake))
        return 1.0 / (1.0 + math.exp(-diff))


class FakeNewsEnsembleClassifier:
    """Ensemble classifier combining TF-IDF ML models + linguistic forensics."""

    def __init__(self, dataset_path: Path = None):
        if dataset_path is None:
            dataset_path = Path(__file__).resolve().parent.parent / "data" / "sample_news_dataset.csv"
        self.dataset_path = dataset_path
        self.backend = "sklearn_ensemble" if HAS_SKLEARN else "numpy_nb_fallback"
        self._train()

    def _train(self) -> None:
        texts, labels = [], []
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                texts.append(row["text"])
                labels.append(1 if row["label"].strip().upper() == "REAL" else 0)

        if HAS_SKLEARN:
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, stop_words="english")
            X = self.vectorizer.fit_transform(texts)
            y = np.array(labels)
            self.lr = LogisticRegression(max_iter=1000, C=1.5)
            self.lr.fit(X, y)
            self.rf = RandomForestClassifier(n_estimators=120, random_state=42)
            self.rf.fit(X, y)
        else:
            self.fallback = _NumpyNaiveBayesFallback()
            self.fallback.fit(texts, labels)

    def analyze(self, text: str) -> Dict[str, Any]:
        findings: List[Dict[str, str]] = []
        fake_weight = 0
        real_weight = 0

        for pattern, weight, label in FAKE_PATTERNS:
            m = pattern.search(text)
            if m:
                fake_weight += weight
                findings.append({"type": "risk", "detail": f"{label} ({m.group(0)!r})"})

        for pattern, weight, label in REAL_PATTERNS:
            m = pattern.search(text)
            if m:
                real_weight += weight
                findings.append({"type": "cred", "detail": f"{label} ({m.group(0)!r})"})

        exclamations = text.count("!")
        words = [w for w in text.split() if w]
        caps_words = [w for w in words if len(w) >= 4 and w.isupper() and any(c.isalpha() for c in w)]
        caps_ratio = len(caps_words) / max(1, len(words))

        if exclamations >= 3:
            fake_weight += min(18, exclamations * 3)
            findings.append({"type": "risk", "detail": f"Excessive exclamation marks ({exclamations})"})
        if caps_ratio > 0.14:
            fake_weight += 14
            findings.append({"type": "risk", "detail": f"High ALL-CAPS density ({round(caps_ratio * 100)}%)"})

        death_claim = bool(re.search(r"\b(died|dead|death|has\s+death|passed\s+away|killed|assassinated|heart\s*attack|cardiac\s+arrest)\b", text, re.I))
        high_stakes = death_claim or bool(re.search(r"\b(president|prime\s+minister|war\s+declared|nuclear|earthquake|resigned|arrested)\b", text, re.I))
        if re.search(r"\b(has\s+death|by\s+heartattack|got\s+died|is\s+died)\b", text, re.I):
            fake_weight += 18
            findings.append({"type": "risk", "detail": "Broken/fabricated phrasing pattern typical of hoax forwards"})
        if high_stakes and real_weight < 14:
            fake_weight += 26 if death_claim else 18
            findings.append({"type": "risk", "detail": "Unattributed high-stakes claim (death/major event) without credible source attribution"})

        if HAS_SKLEARN:
            vec = self.vectorizer.transform([text])
            lr_prob = float(self.lr.predict_proba(vec)[0][1]) * 100.0
            rf_prob = float(self.rf.predict_proba(vec)[0][1]) * 100.0
        else:
            p = self.fallback.predict_real_proba(text) * 100.0
            lr_prob = p
            rf_prob = max(5.0, min(95.0, p + (6.0 if exclamations <= 1 else -12.0)))

        ling_score = max(4.0, min(96.0, 55.0 + real_weight * 1.1 - fake_weight * 1.25))
        ensemble_score = round(lr_prob * 0.35 + rf_prob * 0.25 + ling_score * 0.40, 2)

        return {
            "backend": self.backend,
            "logistic_regression_score": round(lr_prob, 2),
            "random_forest_score": round(rf_prob, 2),
            "linguistic_forensics_score": round(ling_score, 2),
            "ensemble_credibility_score": ensemble_score,
            "fake_signal_weight": fake_weight,
            "real_signal_weight": real_weight,
            "is_death_claim": death_claim,
            "is_high_stakes": high_stakes,
            "findings": findings,
        }
