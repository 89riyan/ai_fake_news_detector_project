"""End-to-end 4-stage AI Fake News Detection, Debugging & Verification Pipeline."""
from pathlib import Path
from typing import Any, Dict, Optional, Union

from debugger import DebugTracer
from image_ocr import analyze_whatsapp_image
from model import FakeNewsEnsembleClassifier
from url_analyzer import analyze_url
from verifier import verify_across_reliable_sites


class FakeNewsDetectorPipeline:
    """Unified multi-modal pipeline accepting Text, URLs, and WhatsApp Images."""

    def**init**(self,dataset_path: Optional[Path] = Path("data sample_news_dataset.csv"),live_network:bool = True): live_network: bool = True):
        self.classifier = FakeNewsEnsembleClassifier(dataset_path=dataset_path)
        self.live_network = live_network

    def _synthesize(
        self,
        tracer: DebugTracer,
        text: str,
        modality_score: float,
        url_audit: Optional[Dict[str, Any]] = None,
        image_audit: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # Stage 2: NLP & Ensemble ML
        nlp = self.classifier.analyze(text)
        tracer.log_stage("2_NLP_AND_ENSEMBLE_ML", {
            "backend": nlp["backend"],
            "logistic_regression_score": nlp["logistic_regression_score"],
            "random_forest_score": nlp["random_forest_score"],
            "linguistic_forensics_score": nlp["linguistic_forensics_score"],
            "fake_signal_weight": nlp["fake_signal_weight"],
            "real_signal_weight": nlp["real_signal_weight"],
        })

        # Stage 3: Cross-verification across reliable websites
        verification = verify_across_reliable_sites(
            claim_text=text,
            nlp_result=nlp,
            url_audit=url_audit,
            live_network=self.live_network,
        )
        tracer.log_stage("3_RELIABLE_WEBSITE_CROSS_VERIFICATION", {
            "search_query": verification["search_query"],
            "wikipedia_status": verification["wikipedia_status"],
            "trusted_source_consensus": verification["trusted_source_consensus"],
            "portals_checked_count": len(verification["portals_checked"]),
        })

        # Stage 4: Weighted Verdict Synthesis (Strict REAL or FAKE)
        if url_audit and url_audit.get("trusted_source") and verification.get("bio_verification_status") != "CONTRADICTED_LIVING":
            lr_adj = max(nlp["logistic_regression_score"], 72.0)
            rf_adj = max(nlp["random_forest_score"], 70.0)
            ling_adj = max(nlp["linguistic_forensics_score"], 68.0)
            final_score = round(
                lr_adj * 0.20
                + rf_adj * 0.15
                + ling_adj * 0.10
                + modality_score * 0.25
                + verification["trusted_source_consensus"] * 0.30,
                2,
            )
        else:
            final_score = round(
                nlp["logistic_regression_score"] * 0.25
                + nlp["random_forest_score"] * 0.20
                + nlp["linguistic_forensics_score"] * 0.15
                + modality_score * 0.15
                + verification["trusted_source_consensus"] * 0.25,
                2,
            )
        verdict = "REAL" if final_score >= 55.0 else "FAKE"
        confidence = round(
            min(98.0, max(58.0, final_score if verdict == "REAL" else 100.0 - final_score)),
            2,
        )

        debug_trace = tracer.finalize(verdict=verdict, confidence=confidence, final_score=final_score)
        return {
            "verdict": verdict,
            "confidence_pct": confidence,
            "weighted_credibility_score": final_score,
            "analyzed_text": text,
            "nlp_analysis": nlp,
            "reliable_sources": verification,
            "url_audit": url_audit,
            "image_audit": image_audit,
            "debug_trace": debug_trace,
        }

    def analyze_text(self, text: str) -> Dict[str, Any]:
        tracer = DebugTracer("TEXT")
        cleaned = text.strip()
        tracer.log_stage("1_INGESTION_TEXT", {
            "char_count": len(cleaned),
            "word_count": len(cleaned.split()),
        })
        return self._synthesize(tracer, cleaned, modality_score=55.0)

    def analyze_url(self, url: str, extra_claim: str = "") -> Dict[str, Any]:
        tracer = DebugTracer("URL")
        url_audit = analyze_url(url, fetch_live=self.live_network)
        if not url_audit.get("valid"):
            raise ValueError(url_audit.get("error", "Invalid URL"))
        text = extra_claim.strip() or url_audit["extracted_text"]
        tracer.log_stage("1_INGESTION_URL", {
            "host": url_audit["host"],
            "is_https": url_audit["is_https"],
            "trusted_source": url_audit["trusted_source"],
            "domain_score": url_audit["domain_score"],
            "fetch_status": url_audit["fetch_status"],
        })
        return self._synthesize(tracer, text, modality_score=float(url_audit["domain_score"]), url_audit=url_audit)

    def analyze_image(self, image_source: Union[str, Path, bytes], ocr_text_override: Optional[str] = None) -> Dict[str, Any]:
        tracer = DebugTracer("WHATSAPP_IMAGE")
        img_audit = analyze_whatsapp_image(image_source, ocr_text_override=ocr_text_override)
        tracer.log_stage("1_INGESTION_WHATSAPP_IMAGE_OCR", {
            "filename": img_audit["filename"],
            "dimensions": f"{img_audit['width']}x{img_audit['height']}",
            "is_whatsapp_ui": img_audit["is_whatsapp_ui"],
            "ocr_engine": img_audit["ocr_engine"],
            "extracted_chars": len(img_audit["extracted_text"]),
        })
        text = img_audit["extracted_text"] or "Unreadable image text"
        return self._synthesize(
            tracer,
            text,
            modality_score=float(img_audit["image_forensics_score"]),
            image_audit=img_audit,
        )
