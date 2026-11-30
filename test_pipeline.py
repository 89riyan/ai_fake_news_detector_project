"""Automated verification tests for Text, URL, and WhatsApp Image pipelines."""
import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.pipeline import FakeNewsDetectorPipeline


def make_synthetic_whatsapp_png() -> bytes:
    img = Image.new("RGB", (420, 480), color=(236, 229, 221))  # WhatsApp #ECE5DD
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 420, 60], fill=(7, 94, 84))          # WhatsApp #075E54 header
    draw.rectangle([20, 80, 400, 440], fill=(255, 255, 255))
    draw.rectangle([40, 110, 360, 145], fill=(200, 25, 25))   # Red alert banner
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def run_tests():
    pipe = FakeNewsDetectorPipeline(live_network=False)

    # Test 1: Fake WhatsApp text forward
    res_fake_text = pipe.analyze_text(
        "URGENT!! Forward to 10 groups to get FREE Rs. 5000 government mobile recharge before midnight deadline!! 100% guaranteed!!"
    )
    assert res_fake_text["verdict"] == "FAKE", f"Expected FAKE, got {res_fake_text}"
    assert len(res_fake_text["debug_trace"]["stages"]) == 3
    print(f"[PASS] Fake Text -> {res_fake_text['verdict']} ({res_fake_text['confidence_pct']}%)")

    # Test 2: Real official ISRO text
    res_real_text = pipe.analyze_text(
        "According to an official statement released by ISRO, engineers completed a key propulsion system test for the Gaganyaan mission, as reported by The Hindu."
    )
    assert res_real_text["verdict"] == "REAL", f"Expected REAL, got {res_real_text}"
    print(f"[PASS] Real Text -> {res_real_text['verdict']} ({res_real_text['confidence_pct']}%)")

    # Test 3: Fake spoofed URL
    res_fake_url = pipe.analyze_url(
        "http://pm-yojana-free-laptop.xyz/claim-now-100-guaranteed",
        extra_claim="Breaking!! Govt giving free laptop today only! Forward to 10 groups!",
    )
    assert res_fake_url["verdict"] == "FAKE", f"Expected FAKE, got {res_fake_url}"
    assert res_fake_url["url_audit"]["domain_score"] < 30
    print(f"[PASS] Fake URL  -> {res_fake_url['verdict']} ({res_fake_url['confidence_pct']}%)")

    # Test 4: Real trusted Reuters URL
    res_real_url = pipe.analyze_url(
        "https://www.reuters.com/world/india/rbi-holds-policy-rate-steady/",
        extra_claim="According to Reuters, the Reserve Bank of India held its benchmark policy rate steady in an official statement.",
    )
    assert res_real_url["verdict"] == "REAL", f"Expected REAL, got {res_real_url}"
    assert res_real_url["url_audit"]["trusted_source"] == "Reuters"
    print(f"[PASS] Real URL  -> {res_real_url['verdict']} ({res_real_url['confidence_pct']}%)")

    # Test 5: WhatsApp screenshot image forensics + OCR text
    wa_bytes = make_synthetic_whatsapp_png()
    res_wa_fake = pipe.analyze_image(
        wa_bytes,
        ocr_text_override="Forwarded many times: URGENT!! Free Rs. 5000 mobile recharge! Click this link now and forward to 10 groups!",
    )
    assert res_wa_fake["image_audit"]["is_whatsapp_ui"] is True
    assert res_wa_fake["verdict"] == "FAKE", f"Expected FAKE, got {res_wa_fake}"
    print(f"[PASS] WhatsApp Image (Fake) -> {res_wa_fake['verdict']} ({res_wa_fake['confidence_pct']}%) | WA UI={res_wa_fake['image_audit']['is_whatsapp_ui']}")

    # Test 6: Google Search redirect-wrapped real NDTV URL (regression test)
    google_wrapped_ndtv = (
        "https://www.google.com/url?opi=89978449&q="
        "https://www.ndtv.com/health/living-healthy/nana-patekars-death-what-happens-when-a-blood-clot-blocks-a-coronary-artery-12173081"
        "&sa=U&ved=2ahUKEwjT0d738KSYAxW5bmwGHQjYHUcQFnoECDYQAQ&usg=AOvVaw1NAqln1-6P786SKgLauNvyq"
    )
    res_ndtv = pipe.analyze_url(google_wrapped_ndtv)
    assert res_ndtv["url_audit"]["host"] == "ndtv.com", f"Expected unwrapped ndtv.com, got {res_ndtv['url_audit']['host']}"
    assert res_ndtv["url_audit"]["trusted_source"] == "NDTV"
    assert res_ndtv["verdict"] == "REAL", f"Expected REAL for NDTV article, got {res_ndtv}"
    print(f"[PASS] Google-Wrapped NDTV URL -> {res_ndtv['verdict']} ({res_ndtv['confidence_pct']}%) | Host={res_ndtv['url_audit']['host']}")

    # Test 7: Unattributed celebrity/world-leader death hoax (regression test)
    res_putin_hoax = pipe.analyze_text(
        "president of Russia is Vladimir Putin has death On 25 november 2026 By heartattack"
    )
    assert res_putin_hoax["verdict"] == "FAKE", f"Expected FAKE for Putin death hoax, got {res_putin_hoax}"
    print(f"[PASS] Putin Death Hoax -> {res_putin_hoax['verdict']} ({res_putin_hoax['confidence_pct']}%)")

    print("ALL 7 PIPELINE VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
