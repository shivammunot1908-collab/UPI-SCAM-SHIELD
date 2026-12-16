import json
import os
import re
from collections import Counter
from datetime import datetime
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# Local JSON storage file for community scam reports
REPORTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports.json")


# ---------------------------------------------------------
# HELPER: Load & Save Community Reports (Local JSON)
# ---------------------------------------------------------
def load_reports():
    """Reads reported scams from reports.json. Creates file if missing."""
    if not os.path.exists(REPORTS_FILE):
        with open(REPORTS_FILE, "w", encoding="utf-8") as f:
            json.dump([], f)
        return []
    try:
        with open(REPORTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, IOError):
        return []


def save_report(entry):
    """Appends a new scam report to reports.json."""
    reports = load_reports()
    reports.insert(0, entry)  # Most recent first
    with open(REPORTS_FILE, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2, ensure_ascii=False)


def get_community_summary():
    """Computes total reports, top scam types and UPI IDs, and recent items."""
    reports = load_reports()
    total = len(reports)
    type_counts = Counter(r.get("scam_type", "Unknown") for r in reports)
    top_types = [{"type": k, "count": v} for k, v in type_counts.most_common(4)]
    upi_counts = Counter(
        r.get("upi_id", "").strip()
        for r in reports
        if r.get("upi_id", "").strip().lower() not in ("", "not provided")
    )
    top_upi_ids = [{"upi_id": k, "count": v} for k, v in upi_counts.most_common(5)]
    recent = reports[:5]
    return {
        "total_reports": total,
        "top_scam_types": top_types,
        "top_upi_ids": top_upi_ids,
        "recent_reports": recent,
    }


# ---------------------------------------------------------
# HELPER: Decode QR Code Image (OpenCV) & Parse UPI String
# ---------------------------------------------------------
def decode_qr_from_file(file_storage):
    """
    Decodes a QR code from an uploaded image using OpenCV.
    Returns (decoded_text, error_message).
    """
    if not file_storage or file_storage.filename == "":
        return "", None

    try:
        file_bytes = np.frombuffer(file_storage.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return "", "Could not read image file. Please upload a valid PNG/JPG."

        detector = cv2.QRCodeDetector()
        data, _, _ = detector.detectAndDecode(img)
        if data:
            return data.strip(), None
        return "", "No QR code detected in the uploaded image."
    except Exception as e:
        return "", f"QR scan skipped: {str(e)}"


def parse_upi_uri(qr_text):
    """
    Extracts pa (UPI ID), pn (Payee Name), am (Amount), tn (Note)
    from a standard upi://pay?... string.
    """
    if not qr_text or not qr_text.lower().startswith("upi://"):
        return {}
    parsed = urlparse(qr_text)
    params = parse_qs(parsed.query)
    return {
        "upi_id": params.get("pa", [""])[0],
        "payee_name": params.get("pn", [""])[0],
        "amount": params.get("am", [""])[0],
        "note": params.get("tn", [""])[0],
        "is_pay_intent": "pay" in parsed.netloc.lower(),
    }


# ---------------------------------------------------------
# CORE: Rule-Based Scam Analyzer
# ---------------------------------------------------------
def analyze_scam(message_text, upi_id, amount, note, screenshot_text, qr_raw_text):
    """
    Evaluates text, UPI metadata, and QR payload using weighted rules.
    Returns a 0-100 risk score, scored findings, scam type, bilingual advice, and action.
    """
    qr_info = parse_upi_uri(qr_raw_text)

    # Merge QR fields if user left manual fields blank
    effective_upi = (upi_id or qr_info.get("upi_id", "")).strip()
    effective_amount = (amount or qr_info.get("amount", "")).strip()
    effective_note = (note or qr_info.get("note", "")).strip()
    payee_name = qr_info.get("payee_name", "").strip()

    combined_text = " ".join(
        filter(None, [message_text, effective_note, screenshot_text, qr_raw_text, payee_name])
    ).lower()

    # Check if input is too short / empty to judge reliably
    meaningful_length = len(combined_text.strip()) + len(effective_upi)
    if meaningful_length < 6:
        return {
            "status": "uncertain",
            "risk_score": 25,
            "scam_type": "Uncertain / Verify Carefully",
            "receive_vs_pay_trap": False,
            "red_flags": ["Very little text or UPI details provided to analyze."],
            "findings": [{
                "message_en": "Very little text or UPI details provided to analyze.",
                "message_hi": "जांच के लिए बहुत कम संदेश या UPI विवरण दिया गया है।",
                "points": 0,
            }],
            "advice_en": (
                "We do not have enough information to confirm if this is safe. "
                "Never enter your UPI PIN unless you are 100% sure you want to send money."
            ),
            "advice_hi": (
                "यह सुरक्षित है या नहीं, इसकी पुष्टि के लिए पर्याप्त जानकारी नहीं है। "
                "जब तक आप पैसे भेजने के लिए 100% सुनिश्चित न हों, अपना UPI पिन कभी न डालें।"
            ),
            "final_action": "Uncertain — Ask a trusted family member or call your bank before proceeding.",
            "final_action_hi": "रुकें और परिवार के किसी भरोसेमंद सदस्य से पूछें या आगे बढ़ने से पहले बैंक को कॉल करें।",
            "parsed_upi": effective_upi,
            "parsed_amount": effective_amount,
        }

    score = 0
    red_flags = []
    findings = []
    category_scores = {
        "Fake KYC / Bank Impersonation": 0,
        "Electricity / Utility Bill Urgency": 0,
        "Refund / Collect Trap": 0,
        "Lottery / Reward Scam": 0,
        "Accidental Payment Reversal": 0,
        "Fake Job / Task Scam": 0,
        "Investment / Trading Scam": 0,
        "Loan / Advance Fee Scam": 0,
        "Parcel / Courier Scam": 0,
        "Remote Access / Screen-Sharing Scam": 0,
    }

    def add_flag(message_en, points, message_hi):
        nonlocal score
        score += points
        red_flags.append(message_en)
        findings.append({
            "message_en": message_en,
            "message_hi": message_hi,
            "points": points,
        })

    # --- RULE 1: Incoming Money / Refund Claim vs Payment/QR Action ---
    receive_keywords = [
        "receive", "received", "get money", "cashback", "refund", "credit",
        "claim", "prize", "won", "winner", "reward", "bonus", "paise milenge",
        "paise prapt", "inami", "wapas", "पाएं", "पाने", "मिलेंगे", "प्राप्त",
        "कैशबैक", "रिफंड", "इनाम", "जीता", "जीते", "वापस", "पैसे मिलेंगे"
    ]
    pay_action_keywords = [
        "scan", "qr", "enter pin", "upi pin", "approve", "collect", "request",
        "pay", "accept", "click link", "pin dale", "scan kare", "स्कैन",
        "पिन डालें", "पिन डालो", "भुगतान", "पेमेंट", "स्वीकृत", "लिंक पर क्लिक"
    ]

    claims_incoming = any(kw in combined_text for kw in receive_keywords)
    asks_pay_or_qr = (
        any(kw in combined_text for kw in pay_action_keywords)
        or bool(qr_raw_text)
        or qr_info.get("is_pay_intent", False)
    )

    receive_vs_pay_trap = False
    if claims_incoming and asks_pay_or_qr:
        receive_vs_pay_trap = True
        add_flag(
            "CRITICAL TRAP: Message promises incoming money/refund/cashback, "
            "but scanning a QR or entering a UPI PIN ALWAYS debits (sends) money.",
            40,
            "गंभीर खतरा: संदेश पैसे/रिफंड/कैशबैक मिलने का दावा करता है, "
            "लेकिन QR स्कैन करने या UPI पिन डालने से पैसे आपके खाते से कटते हैं।",
        )
        category_scores["Refund / Collect Trap"] += 45

    # --- RULE 2: Urgency & Threat Language ---
    urgency_words = [
        "urgent", "immediately", "today", "tonight", "within 24 hours", "within 2 hours",
        "blocked", "suspended", "disconnected", "cut off", "expire", "deactivated",
        "last warning", "final notice", "legal action", "police", "band ho jayega",
        "तत्काल", "तुरंत", "आज", "आज रात", "24 घंटे", "बंद हो जाएगा", "बंद हो जाएगा",
        "बंद कर दिया जाएगा", "काट दिया जाएगा", "आखिरी चेतावनी", "कनेक्शन काट"
    ]
    found_urgency = [w for w in urgency_words if w in combined_text]
    if found_urgency:
        urgency_points = min(25, 10 + len(found_urgency) * 5)
        add_flag(
            f"High-pressure urgency/fear words detected: {', '.join(found_urgency[:4])}.",
            urgency_points,
            f"संदेश में जल्दबाजी या डराने वाले शब्द मिले: {', '.join(found_urgency[:4])}।",
        )

    # --- RULE 3: Specific Scam Category Signals ---
    kyc_words = ["kyc", "pan card", "aadhaar", "account block", "bank manager", "rbi", "sbi", "hdfc", "icici", "axis", "update pan", "बैंक खाता", "खाता बंद", "बैंक खाते", "बंद हो जाएगा", "अपडेट करें", "सत्यापन", "आधार", "पैन"]
    if any(w in combined_text for w in kyc_words):
        add_flag(
            "Mentions KYC/Bank account update — banks never ask for KYC via random links or UPI.",
            25,
            "KYC या बैंक खाता अपडेट का उल्लेख है — बैंक अनजान लिंक या UPI के जरिए KYC नहीं मांगते।",
        )
        category_scores["Fake KYC / Bank Impersonation"] += 35

    electricity_words = ["electricity", "bijli", "power supply", "meter", "bill unpaid", "disconnection", "mseb", "bescom", "tata power", "बिजली", "बिजली कनेक्शन", "बिजली बिल", "बिल बकाया", "कनेक्शन काट", "बिजली आपूर्ति"]
    if any(w in combined_text for w in electricity_words):
        add_flag(
            "Threatens electricity/utility disconnection — official boards never ask for UPI transfers to personal IDs.",
            25,
            "बिजली या उपयोगिता सेवा काटने की धमकी है — आधिकारिक विभाग निजी UPI ID पर पैसे नहीं मांगते।",
        )
        category_scores["Electricity / Utility Bill Urgency"] += 40

    lottery_words = ["lottery", "kbc", "jackpot", "lucky draw", "congratulations", "won rs", "won ₹", "crore", "lakh", "लॉटरी", "इनाम", "जीता", "जीते", "बधाई हो", "लाख", "करोड़"]
    if any(w in combined_text for w in lottery_words):
        add_flag(
            "Promises lottery or lucky draw winnings — classic advance-fee / PIN scam.",
            30,
            "लॉटरी या इनाम जीतने का दावा है — यह अग्रिम शुल्क या UPI पिन वाला आम धोखाधड़ी तरीका है।",
        )
        category_scores["Lottery / Reward Scam"] += 45

    accidental_words = ["by mistake", "wrongly sent", "galti se", "sent you", "return my money", "accidentally transferred", "गलती से", "गलती से भेज", "गलती से ट्रांसफर", "मेरे पैसे वापस", "पैसे वापस करें"]
    if any(w in combined_text for w in accidental_words):
        add_flag(
            "Claims money was sent by mistake — scammers often send fake SMS alerts and pressure you to pay back.",
            25,
            "गलती से पैसे भेजने का दावा है — धोखेबाज नकली SMS दिखाकर आपको पैसे लौटाने का दबाव डाल सकते हैं।",
        )
        category_scores["Accidental Payment Reversal"] += 40

    job_words = ["work from home", "daily income", "task job", "telegram task", "rating task", "job offer", "घर बैठे कमाई", "दैनिक कमाई", "टास्क जॉब", "नौकरी का ऑफर"]
    if any(w in combined_text for w in job_words):
        add_flag(
            "Mentions a job or task with promised earnings — beware of upfront deposits and paid-task traps.",
            25,
            "नौकरी या टास्क से कमाई का दावा है — पहले पैसे जमा कराने और पेड-टास्क जाल से सावधान रहें।",
        )
        category_scores["Fake Job / Task Scam"] += 40

    investment_words = ["guaranteed return", "double your money", "stock tip", "investment plan", "crypto profit", "निश्चित मुनाफा", "पैसे दोगुने", "निवेश योजना", "शेयर टिप", "क्रिप्टो मुनाफा"]
    if any(w in combined_text for w in investment_words):
        add_flag(
            "Promises guaranteed investment returns — verify registrations and never pay an unsolicited UPI ID.",
            25,
            "निवेश पर निश्चित मुनाफे का वादा है — पंजीकरण की जांच करें और अनजान UPI ID पर पैसे न भेजें।",
        )
        category_scores["Investment / Trading Scam"] += 40

    loan_words = ["instant loan", "loan approved", "processing fee", "loan fee", "advance fee", "तुरंत लोन", "लोन मंजूर", "प्रोसेसिंग फीस", "लोन शुल्क", "अग्रिम शुल्क"]
    if any(w in combined_text for w in loan_words):
        add_flag(
            "Mentions a loan or processing fee — verify the lender and do not pay unexpected fees in advance.",
            25,
            "लोन या प्रोसेसिंग फीस का उल्लेख है — ऋणदाता की पुष्टि करें और अनपेक्षित अग्रिम शुल्क न दें।",
        )
        category_scores["Loan / Advance Fee Scam"] += 40

    parcel_words = ["parcel", "courier", "customs fee", "delivery fee", "package held", "पार्सल", "कूरियर", "सीमा शुल्क", "डिलीवरी शुल्क", "पैकेज रोका"]
    if any(w in combined_text for w in parcel_words):
        add_flag(
            "Mentions a parcel/courier payment — verify delivery status on the courier's official website.",
            20,
            "पार्सल या कूरियर भुगतान का उल्लेख है — कूरियर की आधिकारिक वेबसाइट पर स्थिति जांचें।",
        )
        category_scores["Parcel / Courier Scam"] += 35

    remote_access_words = ["anydesk", "teamviewer", "screen share", "remote access", "quick support", "स्क्रीन शेयर", "रिमोट एक्सेस", "ऐनीडेस्क"]
    if any(w in combined_text for w in remote_access_words):
        add_flag(
            "Requests remote access or screen sharing — this can expose your banking app and OTPs.",
            30,
            "रिमोट एक्सेस या स्क्रीन शेयर करने को कहा गया है — इससे बैंकिंग ऐप और OTP उजागर हो सकते हैं।",
        )
        category_scores["Remote Access / Screen-Sharing Scam"] += 45

    # --- RULE 4: Suspicious / Look-Alike UPI Handles ---
    if effective_upi:
        upi_lower = effective_upi.lower()
        suspicious_terms = [
            "refund", "cashback", "support", "helpdesk", "customercare", "kyc",
            "verify", "official", "prize", "army", "govt", "sbi", "hdfc",
            "paytmcare", "रिफंड", "कैशबैक", "सहायता", "हेल्पडेस्क", "केवाईसी",
            "सत्यापन", "आधिकारिक", "इनाम", "सरकारी", "बैंक", "कस्टमरकेयर",
        ]
        matched_terms = [t for t in suspicious_terms if t in upi_lower]
        if matched_terms:
            add_flag(
                f"Suspicious impersonation keyword in UPI ID ({effective_upi}): {', '.join(matched_terms)}.",
                25,
                f"UPI ID ({effective_upi}) में प्रतिरूपण का संदिग्ध शब्द है: {', '.join(matched_terms)}।",
            )

        # Personal mobile number handle pretending to be an official company/bank
        if re.match(r"^\d{10}@", upi_lower) and any(
            brand in combined_text for brand in ["bank", "electricity", "customer care", "amazon", "flipkart", "support", "kyc", "बैंक", "बिजली", "केवाईसी", "सहायता"]
        ):
            add_flag(
                f"UPI ID ({effective_upi}) is a personal 10-digit phone number, not an official merchant account.",
                20,
                f"UPI ID ({effective_upi}) दस अंकों का निजी फोन नंबर है, आधिकारिक व्यापारी खाता नहीं।",
            )

    # --- RULE 5: Suspicious External Links ---
    if re.search(r"(http://|https://|bit\.ly|tinyurl|apk)", combined_text):
        add_flag(
            "Contains external link or APK reference — avoid clicking unknown links.",
            15,
            "बाहरी लिंक या APK का उल्लेख है — अनजान लिंक पर क्लिक न करें।",
        )

    # --- RULE 6: High Amount Check ---
    try:
        normalized_amount = effective_amount.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
        amt_val = float(re.sub(r"[^\d.]", "", normalized_amount)) if normalized_amount else 0
        if amt_val >= 5000:
            add_flag(
                f"High transaction amount (₹{amt_val:,.0f}) increases financial risk.",
                10,
                f"लेनदेन की राशि अधिक है (₹{amt_val:,.0f}), इससे वित्तीय जोखिम बढ़ता है।",
            )
    except ValueError:
        pass

    # Cap score between 0 and 100
    risk_score = min(100, max(0, score))

    # Determine primary scam type
    best_category = max(category_scores, key=category_scores.get)
    if category_scores[best_category] == 0:
        if risk_score >= 45:
            detected_type = "Suspicious UPI / Social Engineering"
        elif risk_score >= 25:
            detected_type = "Uncertain / Verify Carefully"
        else:
            detected_type = "Low Risk / No Obvious Scam Signals"
    else:
        detected_type = best_category

    # Build clear bilingual advice + single final action
    if risk_score >= 60:
        status = "high_risk"
        advice_en = (
            "HIGH SCAM RISK. You do NOT need to scan a QR code or enter your UPI PIN to receive money. "
            "Entering your PIN will immediately deduct money from your bank account."
        )
        advice_hi = (
            "धोखाधड़ी का बहुत अधिक खतरा! पैसे प्राप्त करने के लिए QR कोड स्कैन करने या UPI पिन डालने की कोई जरूरत नहीं होती। "
            "पिन डालते ही आपके बैंक खाते से पैसे कट जाएंगे।"
        )
        final_action = "Do NOT scan, approve, or enter your UPI PIN. Block the sender immediately."
    elif risk_score >= 25:
        status = "uncertain"
        advice_en = (
            "CAUTION — UNCERTAIN OR SUSPICIOUS. Some warning signs were detected. "
            "Verify the person or organization using an official phone number before sending any money."
        )
        advice_hi = (
            "सावधान रहें — संदिग्ध संकेत मिले हैं। पैसे भेजने से पहले आधिकारिक नंबर पर कॉल करके सामने वाले की पहचान की पुष्टि करें।"
        )
        final_action = "Pause and verify independently. Never share OTP or UPI PIN with anyone."
        final_action_hi = "रुकें और स्वतंत्र रूप से पुष्टि करें। किसी को भी OTP या UPI पिन न बताएं।"
    else:
        status = "low_risk"
        if not red_flags:
            add_flag(
                "No common scam keywords or QR traps detected in the provided input.",
                0,
                "दी गई जानकारी में धोखाधड़ी के सामान्य शब्द या QR जाल नहीं मिले।",
            )
        advice_en = (
            "No major scam indicators found, but always double-check the receiver's name on your UPI app screen "
            "before entering your PIN."
        )
        advice_hi = (
            "कोई बड़ा धोखाधड़ी संकेत नहीं मिला, लेकिन पिन डालने से पहले अपने UPI ऐप पर पैसे पाने वाले का नाम जरूर जांच लें।"
        )
        final_action = "Safe to proceed only if you personally know and trust the receiver."
        final_action_hi = "केवल तभी आगे बढ़ें जब आप पैसे पाने वाले को व्यक्तिगत रूप से जानते और भरोसा करते हों।"

    if risk_score >= 60:
        final_action_hi = "स्कैन न करें, अनुरोध स्वीकार न करें और UPI पिन न डालें। भेजने वाले को तुरंत ब्लॉक करें।"

    return {
        "status": status,
        "risk_score": risk_score,
        "scam_type": detected_type,
        "receive_vs_pay_trap": receive_vs_pay_trap,
        "red_flags": red_flags,
        "findings": findings,
        "advice_en": advice_en,
        "advice_hi": advice_hi,
        "final_action": final_action,
        "final_action_hi": final_action_hi,
        "parsed_upi": effective_upi,
        "parsed_amount": effective_amount,
    }


# ---------------------------------------------------------
# ROUTES
# ---------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    summary = get_community_summary()
    return render_template("index.html", summary=summary)


@app.route("/analyze", methods=["POST"])
def analyze():
    message_text = request.form.get("message_text", "")
    upi_id = request.form.get("upi_id", "")
    amount = request.form.get("amount", "")
    note = request.form.get("note", "")
    screenshot_text = request.form.get("screenshot_text", "")
    qr_file = request.files.get("qr_image")

    qr_raw_text, qr_error = decode_qr_from_file(qr_file)
    result = analyze_scam(
        message_text=message_text,
        upi_id=upi_id,
        amount=amount,
        note=note,
        screenshot_text=screenshot_text,
        qr_raw_text=qr_raw_text,
    )
    result["qr_decoded"] = qr_raw_text
    result["qr_error"] = qr_error
    return jsonify(result)


@app.route("/report", methods=["POST"])
def report():
    data = request.get_json(silent=True) or {}
    upi_id = (data.get("upi_id") or "").strip()
    message_text = (data.get("message_text") or "").strip()
    scam_type = (data.get("scam_type") or "Suspicious UPI / Message").strip()
    risk_score = data.get("risk_score", 0)

    if not upi_id and not message_text:
        return jsonify({"ok": False, "error": "Please enter a UPI ID or message before reporting."}), 400

    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "upi_id": upi_id if upi_id else "Not provided",
        "snippet": (message_text[:90] + "...") if len(message_text) > 90 else (message_text or "QR / Handle report"),
        "scam_type": scam_type,
        "risk_score": risk_score,
    }
    save_report(entry)
    return jsonify({"ok": True, "summary": get_community_summary()})


if __name__ == "__main__":
    app.run(debug=True, port=5000)