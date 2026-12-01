"""Krishi Saathi intent and knowledge engine.

Intent + entity matching over the disease knowledge base, weather-risk rules and
sample market data. English responses are local. Hindi and Marathi responses pass
through backend translation before the API returns them; the API fails closed with
a localized notice when translation is not configured. Gemini remains optional.
"""
import json
import os
import unicodedata
from pathlib import Path

from knowledge import K, weather_risk
import gemini
from plant_taxonomy import resolve_plant_id

DATA = Path(os.environ.get(
    "AGRIVISION_RUNTIME_DATA_DIR", Path(__file__).resolve().parent.parent / "data"
))
MARKET = DATA / "market.json"

LANGS = ["en", "mr", "hi"]
LANG_NAMES = {"en": "English", "hi": "हिन्दी", "mr": "मराठी"}
VOICE_LANG = {"en": "en-IN", "hi": "hi-IN", "mr": "mr-IN"}

SEVERITY_WORD = {
    "en": {0: "None", 1: "Low", 2: "Moderate", 3: "High"},
    "hi": {0: "कोई नहीं", 1: "कम", 2: "मध्यम", 3: "अधिक"},
    "mr": {0: "नाही", 1: "कमी", 2: "मध्यम", 3: "जास्त"},
    "bn": {0: "নেই", 1: "কম", 2: "মাঝারি", 3: "বেশি"},
    "ta": {0: "இல்லை", 1: "குறைவு", 2: "நடுத்தரம்", 3: "அதிகம்"},
    "te": {0: "లేదు", 1: "తక్కువ", 2: "మధ్యమ", 3: "ఎక్కువ"},
}
LEVEL_WORD = {
    "en": {"High": "High", "Moderate": "Moderate", "Low": "Low"},
    "hi": {"High": "अधिक", "Moderate": "मध्यम", "Low": "कम"},
    "mr": {"High": "जास्त", "Moderate": "मध्यम", "Low": "कमी"},
    "bn": {"High": "বেশি", "Moderate": "মাঝারি", "Low": "কম"},
    "ta": {"High": "அதிகம்", "Moderate": "நடுத்தரம்", "Low": "குறைவு"},
    "te": {"High": "ఎక్కువ", "Moderate": "మధ్యమ", "Low": "తక్కువ"},
}
CROP_NAME = {
    "en": {"Wheat": "Wheat", "Corn": "Corn", "Potato": "Potato"},
    "hi": {"Wheat": "गेहूं", "Corn": "मक्का", "Potato": "आलू"},
    "mr": {"Wheat": "गहू", "Corn": "मका", "Potato": "बटाटा"},
    "bn": {"Wheat": "গম", "Corn": "ভুট্টা", "Potato": "আলু"},
    "ta": {"Wheat": "கோதுமை", "Corn": "மக்காச்சோளம்", "Potato": "உருளைக்கிழங்கு"},
    "te": {"Wheat": "గోధుమ", "Corn": "మొక్కజొన్న", "Potato": "బంగాళదుంప"},
}
CROP_SYNONYMS = {
    "Wheat": ["wheat", "गेहूं", "गेहूँ"],
    "Corn": ["corn", "maize", "मक्का", "मक्के"],
    "Potato": ["potato", "आलू"],
}
SYNONYMS = {
    "potatolateblight": ["late blight", "पछेती झुलसा", "blight"],
    "potatoearlyblight": ["early blight", "अगेती झुलसा", "blight"],
    "wheatyellowrust": ["yellow rust", "stripe rust", "पीला रतुआ", "rust"],
    "wheatbrownrust": ["brown rust", "leaf rust", "भूरा रतुआ", "rust"],
    "corncommonrust": ["common rust", "सामान्य रतुआ", "rust"],
    "corngrayleafspot": ["gray leaf spot", "grey leaf spot", "ग्रे लीफ स्पॉट"],
    "cornnorthernleafblight": ["northern leaf blight", "उत्तरी पत्ती झुलसा"],
}
# Localised disease names (used as matching aliases + shown in replies). English comes from K.
DISEASE_NAMES = {
    "potatolateblight":       {"hi": "आलू का पछेती झुलसा", "mr": "उशिरा झुलसा",     "bn": "দেরি ঝলসা",       "ta": "தாமத கருகல்",     "te": "ఆలస్య మంట"},
    "potatoearlyblight":       {"hi": "आलू का अगेती झुलसा", "mr": "लवकर झुलसा",     "bn": "প্রাথমিক ঝলসা",    "ta": "முற்கால கருகல்",   "te": "త్వరిత మంట"},
    "wheatyellowrust":         {"hi": "गेहूं का पीला रतुआ",  "mr": "पीला रतुआ",      "bn": "হলুদ রতুয়া",      "ta": "மஞ்சள் துரு",      "te": "పసుపు తుప్పు"},
    "wheatbrownrust":          {"hi": "गेहूं का भूरा रतुआ",  "mr": "भूरा रतुआ",      "bn": "ভূরা রতুয়া",     "ta": "பழுப்பு துரு",     "te": "బ్రౌన్ తుప్పు"},
    "riceleafblast":           {"hi": "धान का झोंका रोग",    "mr": "झोंका रोग",      "bn": "ব্লাস্ট রোগ",      "ta": "இலைக்கொப்பு நோய்", "te": "ఆకు మంట"},
    "ricebrownspot":           {"hi": "धान का भूरा धब्बा",   "mr": "भूरा ठिपका",      "bn": "বাদামি দাগ",       "ta": "பழுப்பு புள்ளி",   "te": "గోధుమ మచ్చ"},
    "corncommonrust":          {"hi": "मक्का का सामान्य रतुआ","mr": "सामान्य रतुआ",   "bn": "সাধারণ রতুয়া",    "ta": "பொது துரு",       "te": "సాధారణ తుప్పు"},
    "corngrayleafspot":        {"hi": "मक्का का ग्रे लीफ स्पॉट","mr": "ग्रे लीफ स्पॉट", "bn": "গ্রে লীফ স্পট",    "ta": "கிரே லீஃப் ஸ்பாட்", "te": "గ్రే లీఫ్ స్పాట్"},
    "cornnorthernleafblight":  {"hi": "मक्का का उत्तरी पत्ती झुलसा", "mr": "उत्तरी पत्ती झुलसा", "bn": "উত্তরী পাতা ঝলসা", "ta": "வடக்கு இலை கருகல்", "te": "ఉత్తర ఆకు మంట"},
}
# Extra regional synonyms / transliterations to improve matching across dialects.
ALT_ALIASES = {
    "wheatbrownrust":        ["বাদামি রতুয়া", "గోధుమ తుప్పు", "भूरा रतुआ", "brown leaf rust"],
    "wheatyellowrust":       ["पीला रतुआ", "পীলা রতুয়া", "stripe rust", "மஞ்சள் ரதுவா"],
    "potatolateblight":      ["আলুর দেরি ঝলসা", "उशिरा पॉवर", "late blight of potato"],
    "potatoearlyblight":     ["আগের ঝলসা", "लवकर झुलसा"],
    "riceleafblast":         ["পাতা পোড়া রোগ", "पोड़ा রोग", "நெல் கொப்பு நோய்", "బ్లాస్ట్ రోగం"],
    "ricebrownspot":         ["ভূরা দাগ", "ধানের বাদামি দাগ"],
    "corngrayleafspot":      ["grey leaf spot", "gray spot"],
    "cornnorthernleafblight": ["northern corn leaf blight", "வடக்கு கருகல்"],
}
CROP_CALENDAR = {
    "Wheat": "India: sow Nov-Dec (rabi), harvest Mar-Apr. Irrigate at crown-root initiation and grain-filling; split nitrogen into two doses.",
    "Corn": "Sow with monsoon (Jun-Jul) or as rabi (Nov-Dec in the south); harvest 90-120 days. Keep drainage and balanced nitrogen.",
    "Potato": "Plant Oct-Nov (rabi) in the plains; harvest 90-110 days. Use certified seed, ridge for drainage, avoid waterlogging.",
    "Rice": "Nursery Jun-Jul, transplant with the monsoon; or rabi (Nov-Dec) with irrigation. Hold water, avoid excess nitrogen to limit blast.",
}
CROP_CALENDAR_HI = {
    "Wheat": "भारत: बुवाई नवंबर-दिसंबर (रबी), कटाई मार्च-अप्रैल। क्राउन रूट इनिशिएशन व दाना भराई पर सिंचाई; नाइट्रोजन दो भागों में डालें।",
    "Corn": "मानसून (जून-जुलाई) या रबी (दक्षिण में नवंबर-दिसंबर) में बोएं; 90-120 दिन में कटाई। जल निकासी व संतुलित नाइट्रोजन रखें।",
    "Potato": "मैदान में अक्टूबर-नवंबर (रबी) रोपण; 90-110 दिन में कटाई। प्रमाणित बीज, जल निकासी के लिए क्यारियां, जलभराव से बचें।",
    "Rice": "नर्सरी जून-जुलाई, मानसून से रोपाई; या रबी (नवंबर-दिसंबर) सिंचाई से। पानी बनाए रखें; झोंका रोग से बचने अतिशय नाइट्रोजन से बचें।",
}
LABELS = {
    "en": {"crop": "Crop", "severity": "Severity", "symptoms": "Symptoms", "treatment": "Treatment", "organic": "Organic / low-cost", "prevention": "Prevention"},
    "hi": {"crop": "फसल", "severity": "गंभीरता", "symptoms": "लक्षण", "treatment": "इलाज", "organic": "जैविक/किफायती", "prevention": "रोकथाम"},
    "mr": {"crop": "पीक", "severity": "तीव्रता", "symptoms": "लक्षणे", "treatment": "उपचार", "organic": "सेंद्रिय/किफायती", "prevention": "प्रतिबंध"},
    "bn": {"crop": "ফসল", "severity": "মাত্রা", "symptoms": "লক্ষণ", "treatment": "চিকিৎসা", "organic": "জৈব/সাশ্রয়ী", "prevention": "প্রতিরোধ"},
    "ta": {"crop": "பயிர்", "severity": "தீவிரம்", "symptoms": "அறிகுறிகள்", "treatment": "சிகிச்சை", "organic": "இயற்கை/மலிவான", "prevention": "தடுப்பு"},
    "te": {"crop": "పంట", "severity": "తీవ్రత", "symptoms": "లక్షణాలు", "treatment": "చికిత్స", "organic": "సేంద్రియ/చౌక", "prevention": "నివారణ"},
}

T = {
    "en": {
        "greeting": "Namaste! I'm Krishi Saathi, your farming assistant. Ask me about crop diseases, treatment, prevention, today's disease risk, or market prices.",
        "help": "I can answer general farming questions and provide existing crop guidance. The active catalogue has 17 plants, but catalogue membership is not AI support; no disease model is currently approved.\nTry: \"treatment for late blight\" or tap a suggestion.",
        "thanks": "You're welcome! Wishing you a healthy harvest. 🌾",
        "fallback": "I'm not sure I understood. Ask about a disease (e.g. late blight, yellow rust, leaf blast), its treatment, prevention, today's disease risk, or prices.",
        "ask_disease": "Which crop or disease would you like to know about? For example: late blight, yellow rust, brown rust, leaf blast, brown spot, common rust, gray leaf spot.",
        "ask_crop": "Which crop? Existing sowing-calendar guidance is available for Wheat, Corn and Potato.",
        "no_disease": "No AI-approved disease model is currently available. I can still provide existing farmer guidance for supported knowledge-base entries.",
        "clarify": "Did you mean: {names}? Please specify one so I can advise accurately.",
        "weather_none": "I don't have your local weather yet. Open the Weather & Risk page, load your location or a city, then ask me again.",
        "weather_low": "Current weather shows low disease risk. Keep scouting your fields weekly.",
        "weather_intro": "Based on your saved weather, disease risk:",
        "market_intro": "Sample crop prices (₹/quintal):",
        "market_note": "These are sample indicative prices for demonstration. Connect Agmarknet/eNAM for live mandi rates.",
        "list_crops": "The active catalogue contains Apple, Maize (Corn), Soybean, Potato, Tomato, Grapes, Citrus, Wheat, Sorghum, Groundnut, Blueberry, Cherry, Peach, Bell Pepper, Raspberry, Squash and Strawberry. This catalogue does not imply AI support; no model is currently AI-approved.",
        "last_scan_none": "Analyze a leaf image first, then I can explain its result and treatment.",
        "note_en": "Detailed advice is shown in English. You can switch the language to English or हिन्दी anytime.",
        "cal_intro": "Crop calendar:",
        "disclaimer": "⚠️ AI screening only - confirm with your local agriculture expert / Krishi Vigyan Kendra before any treatment.",
        "crop_list": "Diseases I know for {crop}: {list}. Ask about any one, e.g. \"treatment for {first}\".",
    },
    "hi": {
        "greeting": "नमस्ते! मैं कृषि साथी हूँ, आपकी कृषि सहायक। फसल रोग, इलाज, रोकथाम, आज का रोग जोखिम या बाजार भाव के बारे में पूछें।",
        "help": "मैं ये कर सकती हूँ:\n• रोग की पहचान व लक्षण बताना\n• इलाज (रासायनिक + जैविक) और रोकथाम\n• आपके क्षेत्र के मौसम आधारित रोग जोखिम\n• नमूना बाजार भाव व बुवाई/कटाई कैलेंडर\n• समर्थित फसलें: गेहूं, मक्का, आलू, धान\nपूछें: \"पछेती झुलसे का इलाज\" या सुझाव चुनें।",
        "thanks": "धन्यवाद! आपकी फसल अच्छी हो। 🌾",
        "fallback": "मैं समझ नहीं पाई। किसी रोग (जैसे पछेती झुलसा, पीला रतुआ, झोंका रोग), इलाज, रोकथाम, आज का मौसम जोखिम या भाव के बारे में पूछें।",
        "ask_disease": "आप किस फसल या रोग के बारे में जानना चाहते हैं? जैसे: पछेती झुलसा, पीला रतुआ, भूरा रतुआ, झोंका रोग, भूरा धब्बा, सामान्य रतुआ, ग्रे लीफ स्पॉट।",
        "ask_crop": "किस फसल के लिए? गेहूं, मक्का, आलू और धान की बुवाई व कटाई का समय बता सकती हूँ।",
        "no_disease": "यह रोग नहीं मिला। मैं गेहूं (भूरा/पीला रतुआ), मक्का (सामान्य रतुआ, ग्रे लीफ स्पॉट, उत्तरी पत्ती झुलसा), आलू (अगेती/पछेती झुलसा), धान (झोंका रोग, भूरा धब्बा) में सलाह दे सकती हूँ।",
        "clarify": "क्या आप मतलब: {names}? कृपया एक बताएं ताकि मैं सही सलाह दे सकूँ।",
        "weather_none": "आपका स्थानीय मौसम अभी नहीं है। मौसम और जोखिम पेज खोलकर स्थान/शहर लोड करें, फिर पूछें।",
        "weather_low": "वर्तमान मौसम में रोग जोखिम कम है। साप्ताहिक निगरानी रखें।",
        "weather_intro": "आपके सहेजे मौसम के अनुसार रोग जोखिम:",
        "market_intro": "नमूना फसल भाव (₹/क्विंटल):",
        "market_note": "ये प्रदर्शन के लिए नमूना भाव हैं। वास्तविक दरों के लिए Agmarknet/eNAM जोड़ें।",
        "list_crops": "AgriVision AI इन फसलों के रोग पहचानता है: 🌾 गेहूं, 🌽 मक्का, 🥔 आलू, 🍚 धान। इन सभी पर मैं सलाह दे सकता हूँ।",
        "last_scan_none": "पहले पत्ती की फोटो जांचें, फिर मैं उसका परिणाम और इलाज बता सकती हूँ।",
        "note_en": "",
        "cal_intro": "फसल कैलेंडर:",
        "disclaimer": "⚠️ यह केवल AI जांच है - किसी भी उपचार से पहले स्थानीय कृषि विशेषज्ञ / कृषि विज्ञान केंद्र से पुष्टि करें।",
        "crop_list": "{crop} के ज्ञात रोग: {list}. किसी एक के बारे में पूछें, जैसे \"{first} का इलाज\"।",
    },
    "mr": {
        "greeting": "नमस्कार! मी कृषी साथी आहे, तुमचा शेती सहाय्यक. पीक रोग, उपचार, प्रतिबंध, आजचा रोग धोका किंवा बाजार भाव विचारा.",
        "help": "मी हे करू शकतो:\n• रोग ओळख व लक्षणे सांगणे\n• उपचार (रासायनिक + सेंद्रिय) व प्रतिबंध\n• तुमच्या भागातील हवामानावर आधारित रोग धोका\n• नमुना बाजार भाव व वित्तणूक/कापणी कॅलेंडर\n• पीक: गहू, मका, बटाटा, तांदूळ\nविचारा: \"उशिरा झुलसा उपचार\" किंवा सूचना निवडा.",
        "thanks": "धन्यवाद! तुमचे पीक चांगले होवो. 🌾",
        "fallback": "मला नीट समजले नाही. रोग (उदा. उशिरा झुलसा, पीला रतुआ, झोंका रोग), उपचार, प्रतिबंध, आजचा हवामान धोका किंवा भाव विचारू शकता.",
        "ask_disease": "कोणत्या पीक किंवा रोगाबद्दल जाणून घ्यायचे? उदा.: उशिरा झुलसा, पीला रतुआ, भूरा रतुआ, झोंका रोग, भूरा ठिपका, सामान्य रतुआ, ग्रे लीफ स्पॉट.",
        "ask_crop": "कोणत्या पिकासाठी? गहू, मका, बटाटा व तांदूळ यांच्या वित्तणूक व कापणीची वेळ सांगू शकतो.",
        "no_disease": "हा रोग सापडला नाही. मी गहू, मका, बटाटा, तांदूळ यांच्या रोगांवर सल्ला देतो.",
        "clarify": "तुमचा म्हणणे: {names}? कृपया एक नमूद करा मी नेमकी माहिती देऊ शकेन.",
        "weather_none": "तुमचे हवामान अजून नाही. हवामान व धोका पान उघडून स्थान/शहर लोड करा, मग विचारा.",
        "weather_low": "सध्याच्या हवामानात रोग धोका कमी आहे. आठवड्यातून शेताची तपासणी करत राहा.",
        "weather_intro": "तुमच्या हवामानानुसार रोग धोका:",
        "market_intro": "नमुना पीक भाव (₹/क्विंटल):",
        "market_note": "हे प्रदर्शनासाठी नमुना भाव आहेत. थेट दरांसाठी Agmarknet/eNAM जोडा.",
        "list_crops": "AgriVision AI यांचे रोग शोधते: 🌾 गहू, 🌽 मका, 🥔 बटाटा, 🍚 तांदूळ. या सर्वांवर मी सल्ला देतो.",
        "last_scan_none": "आधी पानाचे छायाचित्र तपासा, मग मी त्याचा निकाल व उपचार सांगतो.",
        "note_en": "तपशीलवार सल्ला इंग्रजीत आहे. तुम्ही भाषा बदलून इंग्रजी किंवा हिंदी निवडू शकता.",
        "cal_intro": "पीक कॅलेंडर:",
        "disclaimer": "⚠️ हे फक्त AI तपासणी आहे - उपचार करण्यापूर्वी स्थानिक कृषी तज्ज्ञ / कृषी विज्ञान केंद्राशी तपासा.",
        "crop_list": "{crop} यांचे ज्ञात रोग: {list}. एकाविषयी विचारा, उदा. \"{first} उपचार\".",
    },
    "bn": {
        "greeting": "নমস্কার! আমি কৃষি সাথী, আপনার কৃষি সহায়ক। ফসলের রোগ, চিকিৎসা, প্রতিরোধ, আজকের রোগ ঝুঁকি বা বাজার দাম জিজ্ঞাসা করুন।",
        "help": "আমি পারি:\n• রোগ শনাক্তকরণ ও লক্ষণ বলা\n• চিকিৎসা (রাসায়নিক + জৈব) ও প্রতিরোধ\n• আপনার এলাকার আবহাওয়া অনুযায়ী রোগ ঝুঁকি\n• নমুনা বাজার দাম ও বপন/কাটার ক্যালেন্ডার\n• ফসল: গম, ভুট্টা, আলু, ধান\nজিজ্ঞাসা: \"দেরি ঝলসা চিকিৎসা\" বা পরামর্শ বাছুন।",
        "thanks": "ধন্যবাদ! আপনার ফসল ভালো হোক। 🌾",
        "fallback": "ঠিক বুঝতে পারিনি। রোগ (যেমন দেরি ঝলসা, হলুদ রতুয়া, ব্লাস্ট রোগ), চিকিৎসা, প্রতিরোধ, আজকের আবহাওয়া ঝুঁকি বা দাম জিজ্ঞাসা করতে পারেন।",
        "ask_disease": "কোন ফসল বা রোগ সম্পর্কে জানতে চান? যেমন: দেরি ঝলসা, হলুদ রতুয়া, বাদামি রতুয়া, ব্লাস্ট রোগ, বাদামি দাগ, সাধারণ রতুয়া, গ্রে লীফ স্পট।",
        "ask_crop": "কোন ফসলের জন্য? গম, ভুট্টা, আলু ও ধানের বপন ও কাটার সময় বলতে পারি।",
        "no_disease": "এই রোগটি পাওয়া যায়নি। আমি গম, ভুট্টা, আলু, ধান-এর রোগে পরামর্শ দিই।",
        "clarify": "আপনি কি বোঝাতে চাইছেন: {names}? একটি নির্দিষ্ট করুন যাতে আমি নিখুঁত পরামর্শ দিতে পারি।",
        "weather_none": "আপনার আবহাওয়া এখনো নেই। আবহাওয়া ও ঝুঁকি পাতা খুলে অবস্থান/শহর লোড করুন, তারপর জিজ্ঞাসা করুন।",
        "weather_low": "বর্তমান আবহাওয়ায় রোগ ঝুঁকি কম। প্রতি সপ্তাহে মাঠ পর্যবেক্ষণ করুন।",
        "weather_intro": "আপনার সংরক্ষিত আবহাওয়া অনুযায়ী রোগ ঝুঁকি:",
        "market_intro": "নমুনা ফসল দাম (₹/কুইন্টাল):",
        "market_note": "এগুলো প্রদর্শনের জন্য নমুনা দাম। সরাসরি দামের জন্য Agmarknet/eNAM যুক্ত করুন।",
        "list_crops": "AgriVision AI শনাক্ত করে: 🌾 গম, 🌽 ভুট্টা, 🥔 আলু, 🍚 ধান। এগুলো সব নিয়ে আমি পরামর্শ দিই।",
        "last_scan_none": "আগে পাতার ছবি যাচাই করুন, তারপর আমি ফলাফল ও চিকিৎসা বলতে পারি।",
        "note_en": "বিস্তারিত পরামর্শ ইংরেজিতে দেখানো হয়েছে। ভাষা বদলে ইংরেজি বা হিন্দি বেছে নিতে পারেন।",
        "cal_intro": "ফসল ক্যালেন্ডার:",
        "disclaimer": "⚠️ এটি শুধু AI পরীক্ষা - যেকোনো চিকিৎসার আগে স্থানীয় কৃষি বিশেষজ্ঞ / কৃষি বিজ্ঞান কেন্দ্রের সাথে নিশ্চিত করুন।",
        "crop_list": "{crop}-এর জ্ঞাত রোগ: {list}. যেকোনো একটি সম্পর্কে জিজ্ঞাসা করুন, যেমন \"{first} চিকিৎসা\"।",
    },
    "ta": {
        "greeting": "வணக்கம்! நான் கிருஷி சாதி, உங்கள் விவசாய உதவியாளர். பயிர் நோய், சிகிச்சை, தடுப்பு, இன்றைய நோய் ஆபத்து அல்லது சந்தை விலை பற்றி கேளுங்கள்.",
        "help": "நான் இவற்றை செய்யலாம்:\n• நோய் அடையாளம் மற்றும் அறிகுறிகள்\n• சிகிச்சை (வேதி + இயற்கை) மற்றும் தடுப்பு\n• உங்கள் பகுதி வானிலை அடிப்படையில் நோய் ஆபத்து\n• மாதிரி சந்தை விலை மற்றும் விதைப்பு/அறுவடை நாட்காட்டி\n• பயிர்கள்: கோதுமை, மக்காச்சோளம், உருளைக்கிழங்கு, நெல்\nகேளுங்கள்: \"தாமத கருகல் சிகிச்சை\" அல்லது பரிந்துரை தேர்வு செய்.",
        "thanks": "நன்றி! உங்கள் பயிர் நன்றாக வளரட்டும். 🌾",
        "fallback": "சரியாக புரியவில்லை. நோய் (எ.கா. தாமத கருகல், மஞ்சள் துரு, இலைக்கொப்பு நோய்), சிகிச்சை, தடுப்பு, இன்றைய வானிலை ஆபத்து அல்லது விலை பற்றி கேளுங்கள்.",
        "ask_disease": "எந்த பயிர் அல்லது நோய் பற்றி அறிய விரும்புகிறீர்கள்? எ.கா.: தாமத கருகல், மஞ்சள் துரு, பழுப்பு துரு, இலைக்கொப்பு நோய், பழுப்பு புள்ளி, பொது துரு, கிரே லீஃப் ஸ்பாட்.",
        "ask_crop": "எந்த பயிருக்கு? கோதுமை, மக்காச்சோளம், உருளைக்கிழங்கு, நெல் விதைப்பு மற்றும் அறுவடை நேரத்தை கூற முடியும்.",
        "no_disease": "இந்த நோய் கிடைக்கவில்லை. கோதுமை, மக்காச்சோளம், உருளைக்கிழங்கு, நெல் நோய்களுக்கு ஆலோசனை தருகிறேன்.",
        "clarify": "நீங்கள் குறிப்பிடுவது: {names}? தயவுசெய்து ஒன்றை குறிப்பிடுங்கள், நான் சரியாக ஆலோசனை தருவேன்.",
        "weather_none": "உங்கள் வானிலை இன்னும் இல்லை. வானிலை & ஆபத்து பக்கத்தை திறந்து இடம்/நகரம் ஏற்றவும், பிறகு கேளுங்கள்.",
        "weather_low": "தற்போதைய வானிலையில் நோய் ஆபத்து குறைவு. வாரந்தோறும் வயலை கவனியுங்கள்.",
        "weather_intro": "உங்கள் வானிலைப்படி நோய் ஆபத்து:",
        "market_intro": "மாதிரி பயிர் விலை (₹/குவிண்டால்):",
        "market_note": "இவை செயல்விளக்கத்திற்கான மாதிரி விலைகள். நேரடி விலைக்கு Agmarknet/eNAM இணைக்கவும்.",
        "list_crops": "AgriVision AI கண்டறியும்: 🌾 கோதுமை, 🌽 மக்காச்சோளம், 🥔 உருளைக்கிழங்கு, 🍚 நெல். இவை அனைத்திற்கும் ஆலோசனை தருகிறேன்.",
        "last_scan_none": "முதலில் இலை படத்தை ஆய்வு செய்யவும், பிறகு நான் முடிவு மற்றும் சிகிச்சை கூறுவேன்.",
        "note_en": "விரிவான ஆலோசனை ஆங்கிலத்தில் காட்டப்பட்டுள்ளது. மொழியை மாற்றி ஆங்கிலம் அல்லது இந்தி தேர்ந்தெடுக்கலாம்.",
        "cal_intro": "பயிர் நாட்காட்டி:",
        "disclaimer": "⚠️ இது AI சோதனை மட்டுமே - எந்த சிகிச்சைக்கும் முன் உள்ளூர் வேளாண் நிபுணர் / கிருஷி விஞ்ஞான கேந்திரத்துடன் உறுதி செய்யவும்.",
        "crop_list": "{crop} க்கான நோய்கள்: {list}. ஒன்றைப் பற்றி கேளுங்கள், எ.கா. \"{first} சிகிச்சை\".",
    },
    "te": {
        "greeting": "నమస్తే! నేను కృషి సాథీ, మీ వ్యవసాయ సహాయకుడు. పంట వ్యాధులు, చికిత్స, నివారణ, నేటి వ్యాధి ప్రమాదం లేదా మార్కెట్ ధరల గురించి అడగండి.",
        "help": "నేను ఇవి చేయగలను:\n• వ్యాధి గుర్తింపు మరియు లక్షణాలు\n• చికిత్స (రసాయన + సేంద్రియ) మరియు నివారణ\n• మీ ప్రాంత వాతావరణం ఆధారంగా వ్యాధి ప్రమాదం\n• నమూనా మార్కెట్ ధరలు మరియు విత్తన/పంట క్యాలెండర్\n• పంటలు: గోధుమ, మొక్కజొన్న, బంగాళదుంప, వరి\nఅడగండి: \"ఆలస్య మంట చికిత్స\" లేదా సూచన ఎంచుకోండి.",
        "thanks": "ధన్యవాదాలు! మీ పంట బాగుండాలి. 🌾",
        "fallback": "సరిగా అర్థం కాలేదు. వ్యాధి (ఉదా. ఆలస్య మంట, పసుపు తుప్పు, ఆకు మంట), చికిత్స, నివారణ, నేటి వాతావరణ ప్రమాదం లేదా ధర గురించి అడగవచ్చు.",
        "ask_disease": "ఏ పంట లేదా వ్యాధి గురించి తెలుసుకోవాలి? ఉదా.: ఆలస్య మంట, పసుపు తుప్పు, గోధుమ తుప్పు, ఆకు మంట, గోధుమ మచ్చ, సాధారణ తుప్పు, గ్రే లీఫ్ స్పాట్.",
        "ask_crop": "ఏ పంట కోసం? గోధుమ, మొక్కజొన్న, బంగాళదుంప, వరి విత్తన మరియు పంట సమయం చెప్పగలను.",
        "no_disease": "ఈ వ్యాధి దొరకలేదు. గోధుమ, మొక్కజొన్న, బంగాళదుంప, వరి వ్యాధులపై నేను సలహా ఇస్తాను.",
        "clarify": "మీ అర్థం: {names}? దయచేసి ఒకటి సూచించండి, నేను ఖచ్చితంగా సలహా ఇస్తాను.",
        "weather_none": "మీ వాతావరణం ఇంకా లేదు. వాతావరణం & ప్రమాదం పేజీ తెరచి స్థలం/నగరం లోడ్ చేయండి, తర్వాత అడగండి.",
        "weather_low": "ప్రస్తుత వాతావరణంలో వ్యాధి ప్రమాదం తక్కువ. వారానికి పొలాన్ని పర్యవేక్షించండి.",
        "weather_intro": "మీ వాతావరణం ప్రకారం వ్యాధి ప్రమాదం:",
        "market_intro": "నమూనా పంట ధరలు (₹/క్వింటాల్):",
        "market_note": "ఇవి ప్రదర్శన కోసం నమూనా ధరలు. నేరు ధరల కోసం Agmarknet/eNAM అనుసంధానించండి.",
        "list_crops": "AgriVision AI గుర్తిస్తుంది: 🌾 గోధుమ, 🌽 మొక్కజొన్న, 🥔 బంగాళదుంప, 🍚 వరి. వీటన్నింటిపై నేను సలహా ఇస్తాను.",
        "last_scan_none": "ముందు ఆకు ఫోటో విశ్లేషించండి, తర్వాత నేను ఫలితం మరియు చికిత్స చెబుతాను.",
        "note_en": "వివరణాత్మక సలహా ఇంగ్లీష్‌లో చూపబడింది. భాష మార్చి ఇంగ్లీష్ లేదా హిందీ ఎంచుకోవచ్చు.",
        "cal_intro": "పంట క్యాలెండర్:",
        "disclaimer": "⚠️ ఇది AI పరీక్ష మాత్రమే - ఏ చికిత్సకు ముందైనా స్థానిక వ్యవసాయ నిపుణుడు / కృషి విజ్ఞాన కేంద్రంతో నిర్ధారించుకోండి.",
        "crop_list": "{crop} యొక్క తెలిసిన వ్యాధులు: {list}. ఒకదాని గురించి అడగండి, ఉదా. \"{first} చికిత్స\".",
    },
}

GREETING_KW = ["hi", "hello", "hey", "namaste", "namaskar", "नमस्ते", "नमस्कार", "good morning", "good evening", "good afternoon", "hii", "hyy", "हाय", "hola", "নমস্কার", "வணக்கம்", "হাই", "హాయ్"]
HELP_KW = ["help", "what can you do", "how to use", "मदद", "सहायता", "मार्गदर्शन", "क्या कर", "काय करतो", "உதவி", "సహాయం", "সাহায্য", "সাহায্য করো"]
THANKS_KW = ["thank", "thanks", "thx", "धन्यवाद", "शुक्रिया", "shukriya", "நன்றி", "ధన్యవాదాలు", "ধন্যবাদ"]
MARKET_KW = ["price", "prices", "market", "mandi", "दाम", "भाव", "बाजार", "मूल्य", "விலை", "சந்தை", "ధర", "మార్కెట్", "বাজার", "দাম", "দর"]
WEATHER_KW = ["weather", "mausam", "मौसम", "risk", "धोका", "झुंकि", "आपत्ति", "humidity", "rain", "rainfall", "barsaat", "बारिश", "वातावरण", "வானிலை", "వాతావరణ", "জলবায়", "তাপমাত্রা", "ਮੌਸਮ"]
CALENDAR_KW = ["sow", "sowing", "season", "calendar", "timing", "when to plant", "when to harvest", "बुवाई", "कटाई", "बीज", "விதை", "அறுவடை", "విత్తన", "పంట", "বপন", "মৌসুম", "মাস", "harvest"]
PREVENT_KW = ["prevent", "prevention", "avoid", "बचाव", "रोकथाम", "प्रतिबंध", "निवारण", "प्रतिरोध", "தடுப்பு", "నివారణ", "প্রতিরোধ"]
TREAT_KW = ["treat", "treatment", "cure", "medicine", "spray", "fungicide", "इलाज", "उपचार", "दवा", "छिड़काव", "फफूंदनाशक", "दवाई", "प्रतिकार", "उपाय", "चिकित्सा", "சிகிச்சை", "చికిత్స", "ঔষধ", "চিকিৎসা", "மருந்து", "మందు", "ইলাজ"]
INFO_KW = ["symptom", "what is", "tell me about", "about", "क्या है", "जानकारी", "पहचान", "लक्षण", "बताओ", "அறிகுறி", "என்ன", "లక్షణ", "ఏమిటి", "లక్షణాలు", "লক্ষণ", "কী", "কি", "বীমার", "রোগ কী", "लक्षणे", "நோய் என்ன"]
LIST_KW = ["which crop", "what crop", "supported", "list disease", "list diseases", "कितनी फसल", "कौन सी फसल", "कोणते पीक", "কোন ফসল", "எந்த பயிர்", "ఏ పంట", "कोणते रोग"]


def _tokens(message):
    """Group letters, marks and digits into tokens (keeps Indic vowel matras
    attached, which Python's \\w regex would otherwise split on)."""
    out, cur = [], ""
    for ch in message or "":
        if unicodedata.category(ch)[0] in ("L", "M", "N"):
            cur += ch
        elif cur:
            out.append(cur.lower())
            cur = ""
    if cur:
        out.append(cur.lower())
    return out


def _hit(keywords, message):
    """Token-aware keyword match: phrases match as substrings, single words match
    as tokens (English >=4 chars use prefix match so 'treat' catches 'treatment').
    This avoids short-word false positives like 'দাম' inside 'বাদামি'."""
    m_low = (message or "").lower()
    toks = _tokens(message)
    for k in keywords:
        kl = k.lower()
        if " " in kl:                       # multi-word phrase -> substring
            if kl in m_low:
                return True
        elif kl.isascii():
            if len(kl) <= 3:                # 'hi','hey' etc. -> exact token only
                if kl in toks:
                    return True
            else:                          # 'treat'->'treatment', 'price'->'prices'
                if any(t.startswith(kl) for t in toks):
                    return True
        else:                              # Indic single word -> exact token
            if kl in toks:
                return True
    return False


def detect_intent(message):
    if _hit(THANKS_KW, message):
        return "thanks"
    if _hit(HELP_KW, message):
        return "help"
    if _hit(GREETING_KW, message):
        return "greeting"
    if _hit(MARKET_KW, message):
        return "market"
    if _hit(WEATHER_KW, message):
        return "weather_risk"
    if _hit(CALENDAR_KW, message):
        return "calendar"
    if _hit(PREVENT_KW, message):
        return "prevention"
    if _hit(TREAT_KW, message):
        return "treatment"
    if _hit(INFO_KW, message):
        return "info"
    if _hit(LIST_KW, message):
        return "list_crops"
    return "fallback"


def find_crop(message):
    toks = _tokens(message)
    for crop, aliases in CROP_SYNONYMS.items():
        for a in aliases:
            if a.lower() in toks:
                return crop
    return None


def find_disease(message):
    m = (message or "").lower()
    raw = message or ""
    best = []
    for key, info in K.items():
        if (key == "invalid" or info["crop"] == "Unknown" or info["severity"] == 0
                or resolve_plant_id(info["crop"]) is None):
            continue
        aliases = list(SYNONYMS.get(key, []))
        if info["name"] and info["name"].lower() not in aliases:
            aliases.append(info["name"].lower())
        if info.get("name_hi"):
            aliases.append(info["name_hi"])
        for nm in DISEASE_NAMES.get(key, {}).values():
            if nm:
                aliases.append(nm)
        for nm in ALT_ALIASES.get(key, []):
            if nm:
                aliases.append(nm)
        score = 0
        for a in aliases:
            if not a:
                continue
            if a.isascii():
                if a.lower() in m:
                    score += 1
            elif a in raw:
                score += 1
        if score:
            best.append((score, key))
    if not best:
        return None
    mx = max(b[0] for b in best)
    tops = [k for s, k in best if s == mx]
    if len(tops) > 1:
        return ("ambiguous", tops)
    return tops[0]


_GENERIC_TOKENS = {"it", "its", "this", "that", "treat", "cure", "how", "what",
                    "उस", "इस", "यह", "कैसे", "कसे", "దానికి", "அதற்கு", "প্রতি", "বল"}


def _refers_to_last(message):
    toks = _tokens(message)
    return len(toks) <= 4 or any(t in _GENERIC_TOKENS for t in toks)


def format_disease(info, lang, intent, key=None):
    L = LABELS[lang]
    cn = CROP_NAME[lang].get(info["crop"], info["crop"])
    if key and lang != "en":
        name = DISEASE_NAMES.get(key, {}).get(lang) or (info.get("name_hi") if lang == "hi" else info["name"])
    elif lang == "hi":
        name = info.get("name_hi") or info["name"]
    else:
        name = info["name"]
    sev = SEVERITY_WORD[lang][info["severity"]]
    lines = [f"{L['crop']}: {cn}  •  {name}", f"{L['severity']}: {sev}"]
    if intent == "info" and info.get("symptoms"):
        lines.append(f"{L['symptoms']}: {info['symptoms']}")
    if intent == "treatment":
        treat = info.get("treatment_hi") or info["treatment"] if lang == "hi" else info["treatment"]
        lines.append(f"{L['treatment']}: {treat}")
        if info.get("organic"):
            lines.append(f"{L['organic']}: {info['organic']}")
    if intent == "prevention" and info.get("prevention"):
        lines.append(f"{L['prevention']}: {info['prevention']}")
    lines.append(T[lang]["disclaimer"])
    if lang not in ("en", "hi") and T[lang].get("note_en"):
        lines.append(T[lang]["note_en"])
    return "\n".join(lines)


def format_market(lang):
    data = json.loads(MARKET.read_text(encoding="utf-8"))
    lines = [T[lang]["market_intro"]]
    for p in data["prices"]:
        arrow = "▲" if p["change"] >= 0 else "▼"
        cn = CROP_NAME[lang].get(p["crop"], p["crop"])
        lines.append(f"• {cn}: ₹{p['price']} /quintal ({arrow} {abs(p['change'])}%)")
    lines.append(T[lang]["market_note"])
    return "\n".join(lines)


def format_weather(risks, lang):
    high = [r for r in risks if r["level"] in ("High", "Moderate")]
    if not high:
        return T[lang]["weather_low"]
    lines = [T[lang]["weather_intro"]]
    for r in high[:4]:
        cn = CROP_NAME[lang].get(r["crop"], r["crop"])
        lines.append(f"• {cn} - {r['disease']}: {LEVEL_WORD[lang][r['level']]} risk. {r['tip']}")
    return "\n".join(lines)


def crop_list_intro(lang, crop, ds):
    cn = CROP_NAME[lang].get(crop, crop)
    lst = ", ".join(ds) if ds else "-"
    first = ds[0] if ds else crop
    return T[lang]["crop_list"].format(crop=cn, list=lst, first=first)


def _lang_name(lang):
    return LANG_NAMES.get(lang, "English")


def _market_summary():
    try:
        data = json.loads(MARKET.read_text(encoding="utf-8"))
        return ", ".join(f"{p['crop']} ₹{p['price']}/quintal" for p in data["prices"])
    except Exception:
        return "unavailable"


def _grounding(lang, context):
    """Compact grounding context passed to Gemini: supported crops, the AgriVision
    disease knowledge base, sample market prices, and the farmer's current context."""
    parts = ["The active AgriVision catalogue contains 17 plants. No disease model is currently AI-approved. "
             "Do not claim plant disease detection support based on catalogue membership or demo predictions."]
    kb = []
    for key, info in K.items():
        if key == "invalid" or info["crop"] == "Unknown" or info["severity"] == 0 or not info.get("plant_id"):
            continue
        sev = [None, "Low", "Moderate", "High"][info["severity"]]
        kb.append(f"- {info['crop']} / {info['name']} (severity {sev}): treatment: {info['treatment']}")
    if kb:
        parts.append("AgriVision disease knowledge base:\n" + "\n".join(kb))
    parts.append(f"Sample market prices (indicative): {_market_summary()}")
    c = []
    if context.get("crop"):
        c.append(f"last scan crop={context['crop']}")
    if context.get("disease"):
        c.append(f"last scan disease={context['disease']}")
    if context.get("severity"):
        c.append(f"last scan severity={context['severity']}")
    w = context.get("weather") or {}
    if w.get("temp") is not None:
        c.append(f"local weather {w['temp']}C, humidity {w.get('humidity')}%, rain {w.get('rain', 0)} mm")
    if c:
        parts.append("Farmer's current context: " + "; ".join(c) + ".")
    return "\n\n".join(parts)


def gemini_enabled():
    return gemini.is_enabled()


def chat(message, lang="en", context=None):
    context = dict(context or {})
    # Drop last-scan context for plants outside the active catalogue. This keeps
    # historical knowledge records from resurfacing through old browser state.
    if context.get("crop") and resolve_plant_id(context["crop"]) is None:
        context.pop("crop", None)
        context.pop("disease", None)
        context.pop("severity", None)
    lang = lang if lang in LANGS else "en"
    msg = (message or "").strip()
    if not msg:
        return {"reply": T[lang]["help"], "lang": lang, "voice": VOICE_LANG[lang], "intent": "help"}

    intent = detect_intent(msg)

    # Fast, offline, no-API responses
    if intent == "greeting":
        return {"reply": T[lang]["greeting"], "lang": lang, "voice": VOICE_LANG[lang], "intent": "greeting"}
    if intent == "thanks":
        return {"reply": T[lang]["thanks"], "lang": lang, "voice": VOICE_LANG[lang], "intent": "thanks"}
    if intent == "help":
        return {"reply": T[lang]["help"], "lang": lang, "voice": VOICE_LANG[lang], "intent": "help"}

    # Gemini-powered answers for disease / agronomy / general questions (when a key is set).
    # The local engine below is always the fallback if Gemini is off or unavailable.
    if gemini.is_enabled():
        reply = gemini.ask(msg, _lang_name(lang), _grounding(lang, context),
                           history=context.get("history"))
        if reply:
            return {"reply": reply, "lang": lang, "voice": VOICE_LANG[lang], "intent": "gemini"}

    if intent in ("info", "treatment", "prevention", "fallback"):
        found = find_disease(msg)
        if found is None and context.get("disease") and _refers_to_last(msg):
            from knowledge import normalize
            key = normalize(context["disease"])
            if key in K:
                found = key
        if isinstance(found, tuple) and found[0] == "ambiguous":
            names = ", ".join(K[k]["name"] for k in found[1])
            return {"reply": T[lang]["clarify"].format(names=names), "lang": lang, "voice": VOICE_LANG[lang], "intent": intent}
        if found:
            info = K[found]
            eff = "info" if intent == "fallback" else intent
            return {"reply": format_disease(info, lang, eff, found), "lang": lang, "voice": VOICE_LANG[lang],
                    "intent": eff, "disease": info["name"], "crop": info["crop"]}
        crop = find_crop(msg)
        if crop:
            ds = [K[k]["name"] for k in K if K[k]["crop"] == crop and K[k]["severity"] > 0 and K[k]["crop"] != "Unknown"]
            return {"reply": crop_list_intro(lang, crop, ds), "lang": lang, "voice": VOICE_LANG[lang], "intent": intent, "crop": crop}
        if intent == "fallback":
            return {"reply": T[lang]["fallback"], "lang": lang, "voice": VOICE_LANG[lang], "intent": "fallback"}
        return {"reply": T[lang]["ask_disease"], "lang": lang, "voice": VOICE_LANG[lang], "intent": intent}

    if intent == "weather_risk":
        w = context.get("weather") or {}
        if w.get("temp") is not None:
            risks = weather_risk(w["temp"], w.get("humidity", 0), w.get("rain", 0))
            return {"reply": format_weather(risks, lang), "lang": lang, "voice": VOICE_LANG[lang], "intent": "weather_risk"}
        return {"reply": T[lang]["weather_none"], "lang": lang, "voice": VOICE_LANG[lang], "intent": "weather_risk"}

    if intent == "market":
        return {"reply": format_market(lang), "lang": lang, "voice": VOICE_LANG[lang], "intent": "market"}

    if intent == "calendar":
        crop = find_crop(msg)
        if crop:
            text = CROP_CALENDAR_HI[crop] if lang == "hi" else CROP_CALENDAR[crop]
            lines = [T[lang]["cal_intro"], text]
            if lang not in ("en", "hi") and T[lang].get("note_en"):
                lines.append(T[lang]["note_en"])
            return {"reply": "\n".join(lines), "lang": lang, "voice": VOICE_LANG[lang], "intent": "calendar", "crop": crop}
        return {"reply": T[lang]["ask_crop"], "lang": lang, "voice": VOICE_LANG[lang], "intent": "calendar"}

    if intent == "list_crops":
        return {"reply": T[lang]["list_crops"], "lang": lang, "voice": VOICE_LANG[lang], "intent": "list_crops"}
    return {"reply": T[lang]["fallback"], "lang": lang, "voice": VOICE_LANG[lang], "intent": "fallback"}
