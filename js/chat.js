/* AgriVision AI - Krishi Saathi multilingual farmer assistant + PWA bootstrap.
   Injects its own styles / manifest / icons, builds a floating chat widget with
   voice in/out, quick replies and last-scan context, and registers the service
   worker for offline installability. Runs on every page. */
(function () {
  "use strict";
  const BACKEND = window.AGRIVISION_API || "http://127.0.0.1:8000";
  const LANGS = [
    { code: "en", name: "English" }, { code: "hi", name: "हिन्दी" }, { code: "mr", name: "मराठी" },
    { code: "bn", name: "বাংলা" }, { code: "ta", name: "தமிழ்" }, { code: "te", name: "తెలుగు" },
  ];
  const VOICE = { en: "en-IN", hi: "hi-IN", mr: "mr-IN", bn: "bn-IN", ta: "ta-IN", te: "te-IN" };
  const LANG_KEY = "agrivision.lang";
  const SPEAKER_KEY = "agrivision.speaker";
  const HIST_KEY = "agrivision.scan-history.v2";
  const WEATHER_KEY = "agrivision.weather.v1";

  const CHIPS = {
    en: [["Treatment for late blight", "treatment for late blight"], ["Prevent yellow rust", "how to prevent yellow rust"], ["Today's disease risk", "weather risk today"], ["Crop prices", "market prices"]],
    hi: [["पछेती झुलसे का इलाज", "पछेती झुलसा का इलाज"], ["पीला रतुआ रोकें", "पीला रतुआ रोकथाम"], ["आज का रोग जोखिम", "आज का रोग जोखिम"], ["फसल भाव", "फसल भाव"]],
    mr: [["उशिरा झुलसा उपचार", "उशिरा झुलसा उपचार"], ["पीला रतुआ प्रतिबंध", "पीला रतुआ प्रतिबंध"], ["आजचा रोग धोका", "आजचा रोग धोका"], ["पीक भाव", "पीक भाव"]],
    bn: [["দেরি ঝলসা চিকিৎসা", "দেরি ঝলসা চিকিৎসা"], ["হলুদ রতুয়া প্রতিরোধ", "হলুদ রতুয়া প্রতিরোধ"], ["আজকের রোগ ঝুঁকি", "আজকের রোগ ঝুঁকি"], ["ফসল দাম", "ফসল দাম"]],
    ta: [["தாமத கருகல் சிகிச்சை", "தாமத கருகல் சிகிச்சை"], ["மஞ்சள் துரு தடுப்பு", "மஞ்சள் துரு தடுப்பு"], ["இன்றைய நோய் ஆபத்து", "இன்றைய நோய் ஆபத்து"], ["பயிர் விலை", "பயிர் விலை"]],
    te: [["ఆలస్య మంట చికిత్స", "ఆలస్య మంట చికిత్స"], ["పసుపు తుప్పు నివారణ", "పసుపు తుప్పు నివారణ"], ["నేటి వ్యాధి ప్రమాదం", "నేటి వ్యాధి ప్రమాదం"], ["పంట ధరలు", "పంట ధరలు"]],
  };
  const GEN_CHIPS = {
    en: [["How to improve soil fertility?", "How can I improve my soil fertility organically?"], ["Govt schemes for farmers", "Which government schemes help small farmers in India?"], ["When to irrigate wheat?", "What is the best time to irrigate wheat?"]],
    hi: [["मिट्टी की उर्वरता कैसे बढ़ाएं?", "मिट्टी की उर्वरता जैविक तरीके से कैसे बढ़ाएं?"], ["किसान योजनाएं", "भारत में छोटे किसानों के लिए कौन सी सरकारी योजनाएं हैं?"], ["गेहूं में सिंचाई", "गेहूं में सिंचाई का सही समय क्या है?"]],
    mr: [["मातीची सुपीकता कशी वाढवावी?", "मातीची सुपीकता सेंद्रियरित्या कशी वाढवावी?"], ["शेतकरी योजना", "लहान शेतकऱ्यांसाठी कोणत्या सरकारी योजना आहेत?"]],
    bn: [["মাটির উর্বরতা কীভাবে বাড়াবেন?", "জৈবিক উপায়ে মাটির উর্বরতা কীভাবে বাড়াবেন?"], ["কৃষক পরিকল্পনা", "ভারতে ছোট কৃষকদের জন্য কোন সরকারি পরিকল্পনা আছে?"]],
    ta: [["மண் வளத்தை எப்படி மேம்படுத்துவது?", "இயற்கை முறையில் மண் வளத்தை எப்படி மேம்படுத்துவது?"], ["விவசாயி திட்டங்கள்", "இந்தியாவில் சிறு விவசாயிகளுக்கு என்ன அரசு திட்டங்கள் உள்ளன?"]],
    te: [["నేల సారాన్ని ఎలా పెంచాలి?", "సేంద్రియంగా నేల సారాన్ని ఎలా పెంచాలి?"], ["రైతు పథకాలు", "భారతదేశంలో చిన్న రైతుల కోసం ఏ ప్రభుత్వ పథకాలు ఉన్నాయి?"]],
  };
  const SCAN_CHIP = { en: "Explain my last scan", hi: "मेरी पिछली जांच बताओ", mr: "माझ्या शेवटच्या स्कॅनचे सांगा", bn: "শেষ স্ক্যান ব্যাখ্যা করো", ta: "கடைசி ஸ்கேனை விளக்கு", te: "నా చివరి స్కాన్ వివరించు" };
  const OFFLINE = { en: "I'm offline right now. Start the backend on port 8000.", hi: "मैं अभी ऑफ़लाइन हूँ। बैकएंड पोर्ट 8000 पर चालू करें।", mr: "मी आत्ता ऑफलाइन आहे. बॅकएंड पोर्ट 8000 वर सुरू करा.", bn: "আমি এখন অফলাইন। ব্যাকএন্ড পোর্ট ৮০০০-এ চালু করুন।", ta: "நான் இப்போது ஆஃப்லைன். பேக்எண்டை போர்ட் 8000-இல் தொடங்கவும்.", te: "నేను ఇప్పుడు ఆఫ్‌లైన్. బ్యాకెండ్‌ను పోర్ట్ 8000 వద్ద ప్రారంభించండి." };

  /* ---------- bootstrap: styles, manifest, icons, service worker ---------- */
  function head(name, attrs) {
    const el = document.createElement(name);
    for (const k in attrs) el.setAttribute(k, attrs[k]);
    document.head.appendChild(el);
    return el;
  }
  head("link", { rel: "stylesheet", href: "css/v3.css" });
  head("link", { rel: "manifest", href: "manifest.webmanifest" });
  head("link", { rel: "icon", type: "image/svg+xml", href: "data/icon.svg" });
  head("link", { rel: "apple-touch-icon", href: "data/icon-512.png" });
  head("meta", { name: "theme-color", content: "#15643a" });
  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => navigator.serviceWorker.register("sw.js").catch(() => {}));
  }

  /* ---------- state ---------- */
  let lang = localStorage.getItem(LANG_KEY) || "en";
  if (!VOICE[lang]) lang = "en";
  let speakerOn = localStorage.getItem(SPEAKER_KEY) === "1";
  let greeted = false, listening = false, llmOn = false;
  const history = []; // [{role, text}] — last 6 turns sent to backend for context
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;

  /* ---------- DOM ---------- */
  const fab = document.createElement("button");
  fab.id = "krishi-fab"; fab.type = "button"; fab.setAttribute("aria-label", "Krishi Saathi assistant");
  fab.innerHTML = '<span class="krishi-fab-emoji">🌾</span><span class="krishi-fab-label">Krishi Saathi</span>';
  document.body.appendChild(fab);

  const panel = document.createElement("div");
  panel.id = "krishi-panel"; panel.setAttribute("role", "dialog"); panel.setAttribute("aria-label", "Krishi Saathi assistant"); panel.hidden = true;
  panel.innerHTML = `
    <div class="krishi-head">
      <div class="krishi-title"><span>🌾</span><div><strong>Krishi Saathi</strong><span id="krishi-llm" class="krishi-llm-badge" hidden>✨ Gemini</span><small id="krishi-sub">AI farming assistant</small></div></div>
      <div class="krishi-head-tools">
        <select id="krishi-lang" aria-label="Language"></select>
        <button type="button" id="krishi-speak" class="krishi-icon-btn" title="Voice replies" aria-label="Toggle voice replies">🔊</button>
        <button type="button" id="krishi-close" class="krishi-icon-btn" aria-label="Close assistant">✕</button>
      </div>
    </div>
    <div id="krishi-messages" class="krishi-messages" aria-live="polite"></div>
    <div id="krishi-chips" class="krishi-chips"></div>
    <div class="krishi-input-row">
      <button type="button" id="krishi-mic" class="krishi-icon-btn krishi-mic" title="Speak" aria-label="Speak your question" hidden>🎙️</button>
      <textarea id="krishi-input" rows="1" placeholder="Ask about a crop disease…" aria-label="Type your question"></textarea>
      <button type="button" id="krishi-send" class="krishi-send" aria-label="Send">➤</button>
    </div>`;
  document.body.appendChild(panel);

  const $ = id => document.getElementById(id);
  const messagesEl = $("krishi-messages"), chipsEl = $("krishi-chips"), input = $("krishi-input");
  const langSel = $("krishi-lang"), micBtn = $("krishi-mic"), speakBtn = $("krishi-speak"), sendBtn = $("krishi-send");

  LANGS.forEach(l => { const o = document.createElement("option"); o.value = l.code; o.textContent = l.name; if (l.code === lang) o.selected = true; langSel.appendChild(o); });
  if (SR) micBtn.hidden = false;
  speakBtn.textContent = speakerOn ? "🔊" : "🔈";
  speakBtn.classList.toggle("is-on", speakerOn);

  /* ---------- helpers ---------- */
  function buildContext() {
    const ctx = {};
    try { const h = JSON.parse(localStorage.getItem(HIST_KEY)) || []; if (Array.isArray(h) && h.length) { const s = h[0]; ctx.crop = s.crop; ctx.disease = s.disease; ctx.severity = s.severity; } } catch (e) {}
    try { const w = JSON.parse(localStorage.getItem(WEATHER_KEY)); if (w && w.temp != null) ctx.weather = { temp: w.temp, humidity: w.humidity, rain: w.rain || 0 }; } catch (e) {}
    return ctx;
  }
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
  function scrollDown() { messagesEl.scrollTop = messagesEl.scrollHeight; }
  function addBubble(role, text) {
    const d = document.createElement("div");
    d.className = "krishi-msg " + (role === "user" ? "krishi-user" : "krishi-bot");
    d.innerHTML = `<div class="krishi-bubble">${esc(text).replace(/\n/g, "<br>")}</div>`;
    messagesEl.appendChild(d); scrollDown(); return d;
  }
  function typing() { const d = document.createElement("div"); d.className = "krishi-msg krishi-bot"; d.id = "krishi-typing"; d.innerHTML = '<div class="krishi-bubble krishi-typing"><span></span><span></span><span></span></div>'; messagesEl.appendChild(d); scrollDown(); }
  function clearTyping() { const t = $("krishi-typing"); if (t) t.remove(); }

  /* ---------- voice ---------- */
  function pickVoice(code) {
    const vs = speechSynthesis.getVoices ? speechSynthesis.getVoices() : [];
    return vs.find(v => v.lang && v.lang.toLowerCase().startsWith(code.slice(0, 2).toLowerCase())) || vs.find(v => v.lang === code) || null;
  }
  function speak(text) {
    if (!speakerOn || !("speechSynthesis" in window)) return;
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text.replace(/[⚠️•]/g, ""));
    u.lang = VOICE[lang] || "en-IN"; const v = pickVoice(u.lang); if (v) u.voice = v;
    u.rate = 0.96; speechSynthesis.speak(u);
  }
  function startVoice() {
    if (!SR) return;
    if (listening) return;
    const r = new SR(); r.lang = VOICE[lang] || "en-IN"; r.interimResults = false; r.maxAlternatives = 1;
    listening = true; micBtn.classList.add("listening");
    r.onresult = e => { const t = e.results[0][0].transcript; input.value = t; input.focus(); send(t); };
    r.onerror = () => {}; r.onend = () => { listening = false; micBtn.classList.remove("listening"); };
    r.start();
  }

  /* ---------- conversation ---------- */
  async function callBackend(text) {
    try {
      const r = await fetch(`${BACKEND}/chat`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, lang, context: { ...buildContext(), history: history.slice(-6) } }),
        signal: AbortSignal.timeout(12000),
      });
      if (!r.ok) throw new Error(String(r.status));
      return await r.json();
    } catch (e) { return { reply: OFFLINE[lang] || OFFLINE.en, intent: "offline", voice: VOICE[lang] }; }
  }
  async function send(text) {
    text = (text || "").trim();
    if (!text) return;
    addBubble("user", text); input.value = ""; input.style.height = ""; typing();
    const d = await callBackend(text);
    clearTyping(); addBubble("bot", d.reply || ""); speak(d.reply || "");
    // keep last 6 turns for context
    history.push({ role: "user", text }); history.push({ role: "bot", text: d.reply || "" });
    if (history.length > 12) history.splice(0, 2);
  }
  function renderChips() {
    chipsEl.innerHTML = "";
    const list = [];
    if (llmOn) list.push(...(GEN_CHIPS[lang] || GEN_CHIPS.en));
    list.push(...(CHIPS[lang] || CHIPS.en));
    try { const h = JSON.parse(localStorage.getItem(HIST_KEY)) || []; if (Array.isArray(h) && h.length) list.unshift([SCAN_CHIP[lang] || SCAN_CHIP.en, "explain my last scan result"]); } catch (e) {}
    list.forEach(([label, text]) => {
      const b = document.createElement("button"); b.type = "button"; b.className = "krishi-chip"; b.textContent = label;
      b.onclick = () => send(text); chipsEl.appendChild(b);
    });
  }
  function open() { panel.hidden = false; fab.classList.add("hide"); input.focus(); if (!greeted) { greeted = true; (async () => { const d = await callBackend("hello"); addBubble("bot", d.reply || ""); })(); } renderChips(); }
  function close() { panel.hidden = true; fab.classList.remove("hide"); if ("speechSynthesis" in window) speechSynthesis.cancel(); }

  /* ---------- events ---------- */
  fab.addEventListener("click", () => (panel.hidden ? open() : close()));
  $("krishi-close").addEventListener("click", close);
  sendBtn.addEventListener("click", () => send(input.value));
  input.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(input.value); } });
  input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 120) + "px"; });
  micBtn.addEventListener("click", startVoice);
  speakBtn.addEventListener("click", () => { speakerOn = !speakerOn; localStorage.setItem(SPEAKER_KEY, speakerOn ? "1" : "0"); speakBtn.textContent = speakerOn ? "🔊" : "🔈"; speakBtn.classList.toggle("is-on", speakerOn); if (!speakerOn && "speechSynthesis" in window) speechSynthesis.cancel(); });
  langSel.addEventListener("change", () => {
    lang = langSel.value; localStorage.setItem(LANG_KEY, lang);
    input.placeholder = lang === "en" ? "Ask about a crop disease…" : "";
    renderChips();
    if (!panel.hidden) { (async () => { const d = await callBackend("hello"); addBubble("bot", d.reply || ""); speak(d.reply || ""); })(); }
  });
  document.addEventListener("keydown", e => { if (e.key === "Escape" && !panel.hidden) close(); });
  if ("speechSynthesis" in window) speechSynthesis.onvoiceschanged = () => pickVoice(VOICE[lang]);
  (async () => { try { const r = await fetch(`${BACKEND}/chat/status`); const d = await r.json(); if (d && d.llm) { llmOn = true; const b = $("krishi-llm"); if (b) b.hidden = false; renderChips(); } } catch (e) {} })();
  renderChips();
})();
