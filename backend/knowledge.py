"""Disease knowledge base and weather-risk engine (no ML dependencies)."""
import json
import os
import re
from pathlib import Path

from plant_taxonomy import resolve_plant_id
from disease_taxonomy import resolve_label_id

RUNTIME_DATA_DIR = Path(os.environ.get(
    "AGRIVISION_RUNTIME_DATA_DIR", Path(__file__).resolve().parent.parent / "data"
))
RULES_PATH = RUNTIME_DATA_DIR / "risk_rules.json"

# key -> crop, name, severity (0 none .. 3 high), symptoms, treatment, organic, prevention, Hindi name/treatment
K = {}


def _add(key, crop, name, sev, symptoms, treatment, organic, prevention, name_hi, treatment_hi):
    rejection = key == "invalid"
    plant_id = None if rejection else resolve_plant_id(crop)
    label_type = "image_rejection" if rejection else "healthy" if sev == 0 else "disease"
    K[key] = dict(crop=crop, name=name, severity=sev, symptoms=symptoms, treatment=treatment,
                  organic=organic, prevention=prevention, name_hi=name_hi, treatment_hi=treatment_hi,
                  plant_id=plant_id, label_type=label_type,
                  label_id=resolve_label_id(plant_id, name, label_type) if plant_id else None,
                  outcome_type="image_rejection" if rejection else "classification")


_add("wheatbrownrust", "Wheat", "Brown Rust (Leaf Rust)", 2,
     "Small round orange-brown pustules scattered on the upper leaf surface.",
     "Spray a recommended fungicide (e.g. propiconazole) at first sign and remove heavily infected leaves.",
     "Neem-oil spray on early infections; remove volunteer wheat plants.",
     "Grow resistant varieties, avoid late sowing, scout fields every week.",
     "गेहूं का भूरा रतुआ", "शुरुआती लक्षण दिखते ही अनुशंसित फफूंदनाशक (जैसे प्रोपिकोनाज़ोल) का छिड़काव करें और संक्रमित पत्तियां हटा दें।")
_add("wheatyellowrust", "Wheat", "Yellow (Stripe) Rust", 3,
     "Yellow stripes of powdery pustules running along the leaf veins.",
     "Apply a suitable fungicide immediately and monitor neighbouring fields; spread is fast in cool, damp weather.",
     "No reliable organic cure; rely on resistant varieties and early removal.",
     "Use rust-resistant varieties, avoid dense sowing, monitor from tillering stage.",
     "गेहूं का पीला रतुआ", "तुरंत उपयुक्त फफूंदनाशक छिड़कें और आसपास के खेतों की निगरानी करें।")
_add("wheathealthy", "Wheat", "Healthy", 0, "No visible disease symptoms.",
     "Crop looks healthy. Continue proper irrigation and care.", "Maintain soil organic matter.",
     "Keep scouting weekly; balanced fertiliser use.", "स्वस्थ गेहूं", "फसल स्वस्थ है। सिंचाई और देखभाल जारी रखें।")
_add("corncommonrust", "Corn", "Common Rust", 2,
     "Brick-red to brown raised pustules on both leaf surfaces.",
     "Apply a fungicide if infection is early and heavy; maintain field hygiene.",
     "Remove infected debris after harvest.", "Plant resistant hybrids and rotate crops.",
     "मक्का का सामान्य रतुआ", "फफूंदनाशक का उपयोग करें और खेत की स्वच्छता बनाए रखें।")
_add("corngrayleafspot", "Corn", "Gray Leaf Spot", 3,
     "Narrow rectangular gray-tan lesions running parallel to the leaf veins.",
     "Apply a disease-management fungicide and avoid excess moisture on leaves.",
     "Improve spacing and airflow; bury crop residue.", "Rotate with non-host crops; use tolerant hybrids.",
     "मक्का का ग्रे लीफ स्पॉट", "फफूंदनाशक का छिड़काव करें और पत्तियों पर अधिक नमी से बचें।")
_add("cornnorthernleafblight", "Corn", "Northern Leaf Blight", 3,
     "Long cigar-shaped gray-green lesions on leaves.",
     "Use a labelled fungicide at early tasselling if lesions are spreading.",
     "Crop rotation and residue management.", "Plant resistant hybrids; avoid continuous maize.",
     "मक्का का उत्तरी पत्ती झुलसा", "फैलाव होने पर अनुशंसित फफूंदनाशक का प्रयोग करें।")
_add("cornhealthy", "Corn", "Healthy", 0, "No visible disease symptoms.",
     "Crop is healthy. Maintain good farming practices.", "Compost and mulch.", "Routine scouting.",
     "स्वस्थ मक्का", "फसल स्वस्थ है। अच्छी कृषि पद्धतियां जारी रखें।")
_add("potatoearlyblight", "Potato", "Early Blight", 2,
     "Dark brown spots with concentric rings (target pattern) on older leaves.",
     "Use a protectant fungicide and remove affected leaves.",
     "Copper-based or neem spray; mulch to avoid soil splash.", "Rotate crops, use certified seed, avoid plant stress.",
     "आलू का अगेती झुलसा", "फफूंदनाशक का उपयोग करें और प्रभावित पत्तियां हटाएं।")
_add("potatolateblight", "Potato", "Late Blight", 3,
     "Water-soaked dark patches, white mould underneath leaves in humid weather; rapid collapse.",
     "Apply an appropriate fungicide immediately, avoid waterlogging and destroy infected plants.",
     "Copper-based sprays only slow spread; remove infected plants quickly.",
     "Use certified seed, ensure drainage, avoid overhead irrigation in cool humid weather.",
     "आलू का पछेती झुलसा", "तुरंत उपयुक्त फफूंदनाशक छिड़कें, जलभराव से बचें और संक्रमित पौधे नष्ट करें।")
_add("potatohealthy", "Potato", "Healthy", 0, "No visible disease symptoms.",
     "Crop is healthy. Continue normal care.", "Maintain crop rotation.", "Routine scouting.",
     "स्वस्थ आलू", "फसल स्वस्थ है। सामान्य देखभाल जारी रखें।")
_add("ricebrownspot", "Rice", "Brown Spot", 2,
     "Oval brown spots with yellow halo on leaves and grains.",
     "Improve soil nutrition (potassium, silicon) and apply a suitable fungicide.",
     "Use seed treatment with Trichoderma; balanced fertiliser.", "Use healthy seed, avoid water stress.",
     "धान का भूरा धब्बा", "मिट्टी का पोषण सुधारें और उपयुक्त फफूंदनाशक छिड़कें।")
_add("riceleafblast", "Rice", "Leaf Blast", 3,
     "Diamond-shaped lesions with grey centres and brown margins.",
     "Use a recommended fungicide (e.g. tricyclazole) and manage field water and nitrogen.",
     "Silicon application and balanced nitrogen reduce severity.", "Plant resistant varieties; avoid excess nitrogen.",
     "धान का झोंका रोग", "अनुशंसित फफूंदनाशक का उपयोग करें और नाइट्रोजन व पानी का प्रबंधन करें।")
_add("ricehealthy", "Rice", "Healthy", 0, "No visible disease symptoms.",
     "Crop is healthy. Continue monitoring.", "Maintain water management.", "Routine scouting.",
     "स्वस्थ धान", "फसल स्वस्थ है। निगरानी जारी रखें।")
_add("invalid", "Unknown", "Not a crop leaf", 0,
     "The image does not look like a supported crop leaf.",
     "Please upload a clear, well-lit photo of a single crop leaf for accurate detection.", "", "",
     "मान्य पत्ती नहीं", "कृपया फसल की पत्ती की साफ़ और अच्छी रोशनी वाली फोटो अपलोड करें।")


# Concrete fertilizer / nutrient + product-type solution per disease. Names product
# types (no exact dosages - always confirm rate with a local expert / product label).
FERTILIZER = {
    "wheatbrownrust": "Spray a triazole fungicide such as propiconazole or tebuconazole at the first sign. Avoid excess nitrogen; keep a balanced NPK with adequate potassium and a foliar zinc spray to strengthen leaf tissue.",
    "wheatyellowrust": "Apply propiconazole or tebuconazole fungicide immediately. Reduce nitrogen, maintain potassium and zinc; lush nitrogen growth favours stripe rust.",
    "corncommonrust": "Use mancozeb or azoxystrobin fungicide if infection is early and heavy. Keep a balanced N-P-K; nitrogen excess raises susceptibility.",
    "corngrayleafspot": "Spray a strobilurin (azoxystrobin) or triazole fungicide. Raise potassium, avoid overhead irrigation and keep spacing for airflow.",
    "cornnorthernleafblight": "Apply a triazole or strobilurin fungicide around early tasselling if lesions spread. Use balanced fertility; avoid nitrogen excess and continuous maize.",
    "potatoearlyblight": "Apply a protectant fungicide such as mancozeb or chlorothalonil; remove affected leaves. Maintain balanced potassium, avoid nitrogen excess and mulch to stop soil splash.",
    "potatolateblight": "Spray a systemic + contact fungicide such as cymoxanil + mancozeb or metalaxyl-M immediately. Ensure drainage, avoid lush nitrogen growth and destroy infected plants.",
    "ricebrownspot": "Strengthen the crop with potassium and silicon nutrition; apply a fungicide such as propiconazole or azoxystrobin. Treat seed with Trichoderma and keep balanced fertiliser.",
    "riceleafblast": "Apply tricyclazole fungicide. Split/reduce nitrogen and maintain potassium and silicon; excess nitrogen (urea) triggers blast, so do not over-apply it.",
    "wheathealthy": "Follow a soil-test-based balanced NPK schedule; add zinc and compost/organic matter for sustained healthy growth.",
    "cornhealthy": "Use soil-test-based NPK; side-dress nitrogen in splits and keep micronutrients (zinc) adequate for a healthy crop.",
    "potatohealthy": "Apply balanced NPK with extra potassium for tuber quality; add compost and maintain micronutrients.",
    "ricehealthy": "Apply balanced NPK with split nitrogen and adequate potassium and silicon; keep monitoring the crop.",
    "invalid": "",
}
FERTILIZER_HI = {
    "wheatbrownrust": "पहले लक्षण पर ट्रायज़ोल फफूंदनाशक (जैसे प्रोपिकोनाज़ोल या टेबुकोनाज़ोल) छिड़काव करें। अत्यधिक नाइट्रोजन से बचें; पर्याप्त पोटाश व जिंक का छिड़काव कर पत्ती मजबूत रखें।",
    "wheatyellowrust": "तुरंत प्रोपिकोनाज़ोल/टेबुकोनाज़ोल फफूंदनाशक छिड़कें। नाइट्रोजन घटाएं, पोटाश व जिंक बनाए रखें; अतिशय नाइट्रोजन पीला रतुआ बढ़ाता है।",
    "corncommonrust": "शुरुआती व अधिक संक्रमण पर मैंकोज़ेब या अज़ोक्सीस्ट्रोबिन फफूंदनाशक लगाएं। संतुलित एन-पी-के रखें; अतिशय नाइट्रोजन से रोग बढ़ता है।",
    "corngrayleafspot": "स्ट्रोबिल्यूरिन (अज़ोक्सीस्ट्रोबिन) या ट्रायज़ोल फफूंदनाशक छिड़कें। पोटाश बढ़ाएं, ऊपर से सिंचाई से बचें और हवा-प्रवाह के लिए दूरी रखें।",
    "cornnorthernleafblight": "कान निकलते समय ट्रायज़ोल/स्ट्रोबिल्यूरिन फफूंदनाशक लगाएं यदि घाव फैल रहे हों। संतुलित खाद; अतिशय नाइट्रोजन व लगातार मक्का बोने से बचें।",
    "potatoearlyblight": "मैंकोज़ेब या क्लोरोथालोनिल जैसा रोकथाम फफूंदनाशक लगाएं; प्रभावित पत्तियां हटाएं। संतुलित पोटाश रखें, अतिशय नाइट्रोजन से बचें व मल्चिंग करें।",
    "potatolateblight": "तुरंत सिस्टमिक+संपर्क फफूंदनाशक (साइमोक्सानिल+मैंकोज़ेब या मेटालैक्सिल-एम) छिड़कें। जल निकासी सुनिश्चित करें, अतिशय नाइट्रोजन से बचें व संक्रमित पौधे नष्ट करें।",
    "ricebrownspot": "पोटाश व सिलिकॉन पोषण से फसल मजबूत करें; प्रोपिकोनाज़ोल/अज़ोक्सीस्ट्रोबिन फफूंदनाशक छिड़कें। बीज उपचार ट्राइकोडर्मा से करें व संतुलित खाद रखें।",
    "riceleafblast": "ट्राइसाइक्लाज़ोल फफूंदनाशक लगाएं। नाइट्रोजन विभाजित/घटाएं व पोटाश-सिलिकॉन बनाएं रखें; अतिशय नाइट्रोजन (यूरिया) झोंका रोग बढ़ाता है।",
    "wheathealthy": "मिट्टी जांच आधारित संतुलित एनपीके अनुसूची रखें; जिंक व कंपोस्ट/जैविक खाद मिलाएं ताकि फसल स्वस्थ रहे।",
    "cornhealthy": "मिट्टी जांच आधारित एनपीके दें; नाइट्रोजन भागों में डालें व जिंक जैसे सूक्ष्म पोषक बनाए रखें।",
    "potatohealthy": "कंद गुणवत्ता के लिए अतिरिक्त पोटाश सहित संतुलित एनपीके दें; कंपोस्ट व सूक्ष्म पोषक बनाए रखें।",
    "ricehealthy": "नाइट्रोजन विभाजित व पर्याप्त पोटाश-सिलिकॉन सहित संतुलित एनपीके दें; फसल स्वस्थ रखने निगरानी करें।",
    "invalid": "",
}


def normalize(label):
    return re.sub(r"[^a-z0-9]", "", str(label).lower())


def lookup(label):
    """Return knowledge for a model label; falls back to a generic entry."""
    key = normalize(label)
    if key == normalize("Not a crop leaf"):
        key = "invalid"
    info = K.get(key)
    if info:
        out = dict(info, known=True)
    else:
        crop, _, rest = str(label).partition("___")
        healthy = "healthy" in label.lower()
        out = dict(crop=crop if rest else "Unknown", name=(rest or label).replace("_", " "), severity=0 if healthy else 2,
                   symptoms="", treatment="Consult a local agriculture expert for a confirmed diagnosis.",
                   organic="", prevention="", name_hi=label, treatment_hi="स्थानीय कृषि विशेषज्ञ से सलाह लें।", known=False,
                   plant_id=resolve_plant_id(crop), label_type="healthy" if healthy else "disease",
                   outcome_type="classification")
        out["label_id"] = resolve_label_id(out["plant_id"], out["name"], out["label_type"]) if out["plant_id"] else None
    out["fertilizer"] = FERTILIZER.get(key, "")
    out["fertilizer_hi"] = FERTILIZER_HI.get(key, "")
    return out


def load_rules():
    return json.loads(RULES_PATH.read_text(encoding="utf-8"))["rules"]


def weather_risk(temp_c, humidity, rain_mm=0.0, rules=None):
    """Score each disease Low/Moderate/High from current weather; highest risk first."""
    out = []
    for r in rules or load_rules():
        t_ok = r["tmin"] <= temp_c <= r["tmax"]
        h_ok = humidity >= r["hmin"]
        wet = rain_mm > 0.2 or humidity >= r["hmin"] + 10
        level = "High" if t_ok and h_ok and wet else "Moderate" if t_ok and h_ok else "Low"
        out.append({"crop": r["crop"], "disease": r["disease"], "level": level, "tip": r["tip"]})
    order = {"High": 0, "Moderate": 1, "Low": 2}
    return sorted(out, key=lambda x: order[x["level"]])
