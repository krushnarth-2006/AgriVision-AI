/* AgriVision AI - shared frontend logic (scan, history, weather + disease risk, dashboard) */
const BACKEND_URL = window.AGRIVISION_API || "http://127.0.0.1:8000";
const HISTORY_KEY = "agrivision.scan-history.v2";
const WEATHER_KEY = "agrivision.weather.v1";
const PROFILE_KEY = "agrivision.profile.v1";
const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const $ = id => document.getElementById(id);
const store = {
    get(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } },
    set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage full */ } }
};
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const readHistory = () => { const h = store.get(HISTORY_KEY, []); return Array.isArray(h) ? h : []; };
const CITIES = { Pune: [18.52, 73.86], Delhi: [28.61, 77.21], Bhopal: [23.26, 77.41], Ludhiana: [30.9, 75.86], Kolkata: [22.57, 88.36], Nagpur: [21.15, 79.09] };

/* ---------- Scan history ---------- */
function renderHistory(target) {
    if (!target) return;
    const scans = readHistory();
    if (!scans.length) { target.innerHTML = '<p class="empty-history">No scans saved yet. Analyze a leaf image to start your field log.</p>'; return; }
    target.innerHTML = scans.slice(0, 8).map(s => `
        <article class="history-item">
            ${s.thumb ? `<img class="history-thumb" src="${esc(s.thumb)}" alt="">` : `<div class="history-icon">${s.healthy ? "OK" : "!"}</div>`}
            <div class="history-copy"><strong>${esc(s.crop && s.crop !== "Unknown" ? s.crop + " - " : "")}${esc(s.disease)}</strong><span>${esc(s.fileName || "Leaf image")}</span></div>
            <span class="sev sev-${esc((s.severity || "None").toLowerCase())}">${esc(s.severity || "None")}</span>
            <div class="history-meta"><strong>${esc(Number(s.confidence).toFixed(1))}%</strong><time>${new Date(s.createdAt).toLocaleString()}</time></div>
        </article>`).join("");
}
function refreshHistory() {
    renderHistory($("scanHistory")); renderHistory($("dashboardHistory"));
    renderDashboard();
}

/* ---------- Backend status ---------- */
async function checkBackend() {
    const status = $("backendStatus");
    if (!status) return;
    try {
        const r = await fetch(`${BACKEND_URL}/health`, { signal: AbortSignal.timeout(5000) });
        if (!r.ok) throw new Error();
        const h = await r.json();
        status.classList.add("is-online");
        status.innerHTML = `<span class="status-dot"></span><span>AI service connected${h.mode === "demo" ? " (demo mode)" : h.loaded ? "" : " - model loading"}</span>`;
    } catch {
        status.classList.remove("is-online");
        status.innerHTML = '<span class="status-dot"></span><span>AI service offline. Start the backend on port 8000.</span>';
    }
}

/* ---------- Upload + analysis ---------- */
const cropImage = $("cropImage"), previewImage = $("previewImage"), scanBtn = $("scanBtn"), result = $("result"), dropZone = $("dropZone");
let selectedFile = null, lastResult = null, lang = store.get("agrivision.lang", "en");

function makeThumb(file) {
    return new Promise(resolve => {
        const img = new Image(), url = URL.createObjectURL(file);
        img.onload = () => {
            const c = document.createElement("canvas"), s = 64 / Math.min(img.width, img.height);
            c.width = c.height = 64;
            c.getContext("2d").drawImage(img, (64 - img.width * s) / 2, (64 - img.height * s) / 2, img.width * s, img.height * s);
            URL.revokeObjectURL(url); resolve(c.toDataURL("image/jpeg", .6));
        };
        img.onerror = () => resolve(""); img.src = url;
    });
}

function setImage(file) {
    if (!file) return;
    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) { result.innerHTML = "<h2>Unsupported image</h2><p>Please select a JPG, PNG, or WEBP file.</p>"; return; }
    if (file.size > MAX_IMAGE_BYTES) { result.innerHTML = "<h2>Image is too large</h2><p>Choose an image smaller than 10 MB.</p>"; return; }
    selectedFile = file;
    if (previewImage.dataset.objectUrl) URL.revokeObjectURL(previewImage.dataset.objectUrl);
    const url = URL.createObjectURL(file);
    previewImage.src = url; previewImage.dataset.objectUrl = url; previewImage.style.display = "block";
    scanBtn.disabled = false;
    result.innerHTML = `<h2>Image ready to analyze</h2><p>${esc(file.name)} - ${(file.size / 1048576).toFixed(2)} MB</p><p>Select Analyze Crop when you are ready.</p>`;
}

function renderResult(d) {
    const hi = lang === "hi";
    const sev = d.severity || "None";
    const sevClass = { None: "none", Low: "low", Moderate: "moderate", High: "high" }[sev] || "none";

    // ── top-3 alternatives ──────────────────────────────────────────────
    const top = (d.top_predictions || []).map(p =>
        `<div class="alt-row">
            <span>${esc(p.crop)} - ${esc(p.name)}</span>
            <div class="confidence-meter"><span style="width:${Math.min(100, p.confidence)}%"></span></div>
            <b>${Number(p.confidence).toFixed(1)}%</b>
        </div>`
    ).join("");

    // ── fertilizer detail rows ──────────────────────────────────────────
    const fertText = hi ? d.fertilizer_hi : d.fertilizer;

    // ── step builder ────────────────────────────────────────────────────
    const step = (num, icon, title, body) => body ? `
        <div class="rx-step">
            <div class="rx-num">${num}</div>
            <div class="rx-body">
                <strong>${icon} ${title}</strong>
                <p>${esc(body)}</p>
            </div>
        </div>` : "";

    // ── healthy vs diseased layout ──────────────────────────────────────
    const isHealthy = d.healthy || sev === "None";
    const rxSteps = isHealthy ? `
        <div class="rx-step">
            <div class="rx-num">✅</div>
            <div class="rx-body"><strong>${hi ? "फसल स्वस्थ है!" : "Crop looks healthy!"}</strong>
            <p>${esc(hi ? d.treatment_hi : d.treatment)}</p></div>
        </div>
        ${fertText ? step("🌱", "🌱", hi ? "खाद सुझाव" : "Fertilizer advice", fertText) : ""}
    ` : `
        ${step("1", "🔍", hi ? "लक्षण" : "Symptoms", d.symptoms)}
        ${step("2", "💉", hi ? "रासायनिक उपचार" : "Chemical treatment", hi ? d.treatment_hi : d.treatment)}
        ${step("3", "💊", hi ? "खाद व पोषण (फर्टिलाइज़र)" : "Fertilizer & nutrients", fertText)}
        ${step("4", "🌿", hi ? "जैविक / कम लागत विकल्प" : "Organic / low-cost option", d.organic)}
        ${step("5", "🛡️", hi ? "भविष्य में रोकथाम" : "Prevention", d.prevention)}
    `;

    result.innerHTML = `
        <div class="result-top">
            <span class="badge">✅ ${hi ? "विश्लेषण पूर्ण" : "ANALYSIS COMPLETE"}</span>
            <div class="result-tools">
                <button type="button" class="text-button" id="langBtn">${hi ? "English" : "हिन्दी"}</button>
                <button type="button" class="text-button" id="printBtn">📄 ${hi ? "PDF सहेजें" : "Save PDF"}</button>
                <button type="button" class="text-button" id="waBtn">📲 WhatsApp</button>
            </div>
        </div>

        <div class="result-hero sev-bg-${sevClass}">
            <div class="result-hero-left">
                <div class="result-crop-label">${d.crop && d.crop !== "Unknown" ? esc(d.crop) : ""}</div>
                <h2 class="result-disease">${esc(hi ? d.name_hi : d.disease)}</h2>
                <span class="sev sev-${sevClass}">${hi ? "गंभीरता" : "Severity"}: ${esc(sev)}</span>
            </div>
            <div class="result-conf">
                <div class="conf-circle">
                    <svg viewBox="0 0 36 36"><path d="M18 2a16 16 0 1 1 0 32A16 16 0 0 1 18 2" fill="none" stroke="#e2efe7" stroke-width="3"/><path d="M18 2a16 16 0 1 1 0 32A16 16 0 0 1 18 2" fill="none" stroke="#1f7a3d" stroke-width="3" stroke-dasharray="${Math.min(100,d.confidence).toFixed(0)} 100" stroke-linecap="round" transform="rotate(-90 18 18)"/></svg>
                    <span>${Number(d.confidence).toFixed(0)}%</span>
                </div>
                <small>${hi ? "विश्वास" : "Confidence"}</small>
            </div>
        </div>

        ${d.low_confidence ? `<div class="warn-box">⚠️ ${hi ? "विश्वास कम है। पत्ती की साफ़, पास से, अच्छी रोशनी में फोटो लें।" : "Low confidence — retake: one leaf, close-up, good daylight, plain background."}</div>` : ""}

        <div class="rx-card">
            <h3 class="rx-title">🩺 ${hi ? "उपचार योजना" : "Treatment Plan"}</h3>
            <div class="rx-steps">${rxSteps}</div>
            <p class="rx-disclaimer">⚠️ ${hi ? "यह AI स्क्रीनिंग है। उपचार से पहले स्थानीय कृषि विशेषज्ञ / कृषि विज्ञान केंद्र से पुष्टि करें।" : "AI screening only — confirm treatment and dosage with your local agriculture expert / Krishi Vigyan Kendra."}</p>
        </div>

        <div class="alt-list"><strong>${hi ? "अन्य संभावनाएं" : "Other possibilities"}</strong>${top}</div>

        <div class="heatmap-card">
            <strong>🔍 ${hi ? "रोग-क्षेत्र हीटमैप" : "Disease-region heatmap"}</strong>
            <canvas id="heatCanvas" width="280" height="280"></canvas>
            <p id="heatStat">${hi ? "पत्ती क्षेत्र विश्लेषण…" : "Analyzing leaf regions…"}</p>
            <button type="button" class="text-button" id="heatToggle">${hi ? "मूल दिखाएं" : "Show original"}</button>
            <span class="heat-note">${hi ? "रंग विश्लेषण: भूरे/पीले धब्बों को चिह्नित करता है। केवल स्क्रीनिंग सहायता।" : "Heuristic colour analysis: highlights brown/yellow patches vs healthy green. Screening aid only."}</span>
        </div>`;

    $("langBtn").onclick = () => { lang = hi ? "en" : "hi"; store.set("agrivision.lang", lang); renderResult(d); };
    $("printBtn").onclick = () => window.print();
    $("waBtn").onclick = () => {
        const isHi = lang === "hi";
        const sevLabel = isHi ? d.severity : d.severity;
        const msg = `🌱 *AgriVision AI — Crop Report*\n\n` +
            `🌾 Crop: ${d.crop}\n` +
            `🦠 Disease: ${isHi ? d.name_hi : d.disease}\n` +
            `⚠️ Severity: ${sevLabel}\n` +
            `📊 Confidence: ${Number(d.confidence).toFixed(1)}%\n\n` +
            `💉 Treatment:\n${isHi ? d.treatment_hi : d.treatment}\n\n` +
            `💊 Fertilizer & nutrients:\n${isHi ? d.fertilizer_hi : d.fertilizer}\n\n` +
            `🌿 Organic option:\n${d.organic}\n\n` +
            `⚠️ Confirm with your local agriculture expert / Krishi Vigyan Kendra before applying any treatment.\n\n` +
            `🔗 Scan more at: http://127.0.0.1:5500/ai.html`;
        window.open(`https://wa.me/?text=${encodeURIComponent(msg)}`, "_blank");
    };
    attachHeatmap(previewImage);
}

/* ---------- Disease-region heatmap (client-side colour segmentation, no model) ---------- */
function attachHeatmap(img) {
    const canvas = $("heatCanvas"), stat = $("heatStat"), toggle = $("heatToggle");
    if (!img || !canvas || !stat) return;
    const run = () => {
        if (!img.naturalWidth) return;
        const max = 300;
        let w = img.naturalWidth, h = img.naturalHeight;
        const s = Math.min(max / w, max / h, 1);
        w = Math.max(1, Math.round(w * s)); h = Math.max(1, Math.round(h * s));
        canvas.width = w; canvas.height = h;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(img, 0, 0, w, h);
        let src;
        try { src = ctx.getImageData(0, 0, w, h); } catch (e) { stat.textContent = "Heatmap unavailable for this image."; return; }
        const heat = ctx.createImageData(w, h), o = src.data, n = w * h; let sick = 0;
        for (let i = 0; i < o.length; i += 4) {
            const r = o[i], g = o[i + 1], b = o[i + 2];
            const green = g > r + 8 && g > b + 8;
            const brown = r > g + 12 && r > b + 5 && g < 130;
            const yellow = r > 170 && g > 140 && b < 120;
            const dark = (r + g + b) < 150;
            const isSick = !green && (brown || yellow || dark);
            if (isSick) sick++;
            heat.data[i] = isSick ? 255 : r; heat.data[i + 1] = isSick ? 45 : g; heat.data[i + 2] = isSick ? 45 : b; heat.data[i + 3] = 255;
        }
        canvas._orig = src; canvas._heat = heat; canvas._show = "heat";
        ctx.putImageData(heat, 0, 0);
        const pct = sick / n * 100;
        stat.innerHTML = `Affected area: <b>${pct < 1 ? "negligible (&lt;1%)" : pct.toFixed(0) + "%"}</b>`;
        if (toggle && !toggle._bound) {
            toggle._bound = true;
            toggle.onclick = () => {
                canvas._show = canvas._show === "heat" ? "orig" : "heat";
                ctx.putImageData(canvas._show === "heat" ? canvas._heat : canvas._orig, 0, 0);
                toggle.textContent = canvas._show === "heat" ? "Show original" : "Show heatmap";
            };
        }
    };
    if (img.complete && img.naturalWidth) run(); else img.onload = run;
}

if (cropImage) cropImage.addEventListener("change", () => setImage(cropImage.files[0]));
if (dropZone) {
    ["dragenter", "dragover"].forEach(n => dropZone.addEventListener(n, e => { e.preventDefault(); dropZone.classList.add("is-dragging"); }));
    ["dragleave", "drop"].forEach(n => dropZone.addEventListener(n, e => { e.preventDefault(); dropZone.classList.remove("is-dragging"); }));
    dropZone.addEventListener("drop", e => setImage(e.dataTransfer.files[0]));
}
if (scanBtn) scanBtn.addEventListener("click", async () => {
    const file = selectedFile || cropImage?.files[0];
    if (!file) return;
    scanBtn.disabled = true; scanBtn.textContent = "Analyzing image...";
    result.innerHTML = '<h2>AI is analyzing the leaf</h2><p>The first prediction may take longer while the model warms up.</p><div class="loading-bar"></div>';
    try {
        const fd = new FormData(); fd.append("file", file);
        const r = await fetch(`${BACKEND_URL}/predict`, { method: "POST", body: fd });
        if (!r.ok) { const e = await r.json().catch(() => ({})); throw new Error(e.detail || `Prediction failed (${r.status})`); }
        const d = await r.json();
        lastResult = d;
        const scan = { disease: d.disease, crop: d.crop, healthy: d.healthy, severity: d.severity, confidence: d.confidence, fileName: file.name, createdAt: new Date().toISOString(), thumb: await makeThumb(file) };
        store.set(HISTORY_KEY, [scan, ...readHistory()].slice(0, 30));
        renderResult(d); refreshHistory();
    } catch (err) {
        result.innerHTML = `<h2>Could not analyze this image</h2><p>${esc(err.message)}. Check that the backend is running and its model has finished loading.</p>`;
    } finally { scanBtn.disabled = false; scanBtn.textContent = "Analyze Crop"; }
});
const clearHistory = $("clearHistory");
if (clearHistory) clearHistory.addEventListener("click", () => { if (confirm("Clear saved scan history from this browser?")) { localStorage.removeItem(HISTORY_KEY); refreshHistory(); } });

/* ---------- Weather + weather-based disease risk ---------- */
let RULES = null;
async function loadRules() {
    if (RULES) return RULES;
    try { RULES = (await (await fetch("data/risk_rules.json")).json()).rules; } catch { RULES = []; }
    return RULES;
}
function scoreRisk(temp, hum, rain, rules) {   // mirrors backend/knowledge.py weather_risk
    const order = { High: 0, Moderate: 1, Low: 2 };
    return rules.map(r => {
        const t = temp >= r.tmin && temp <= r.tmax, h = hum >= r.hmin, wet = rain > 0.2 || hum >= r.hmin + 10;
        return { ...r, level: t && h && wet ? "High" : t && h ? "Moderate" : "Low" };
    }).sort((a, b) => order[a.level] - order[b.level]);
}
const WMO = c => c === 0 ? ["Clear", "☀️"] : c < 4 ? ["Partly cloudy", "⛅"] : c < 50 ? ["Fog", "🌫"] : c < 70 ? ["Rain", "🌧"] : c < 80 ? ["Snow", "❄️"] : c < 90 ? ["Showers", "🌦"] : ["Thunderstorm", "⛈"];

async function fetchWeather(lat, lon, label) {
    const url = `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}&current=temperature_2m,relative_humidity_2m,precipitation,weather_code&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code&timezone=auto&forecast_days=7`;
    const r = await fetch(url);
    if (!r.ok) throw new Error("Weather service unavailable");
    const d = await r.json();
    const w = { label, temp: d.current.temperature_2m, humidity: d.current.relative_humidity_2m, rain: d.current.precipitation || 0, code: d.current.weather_code, time: d.current.time, daily: d.daily, savedAt: Date.now() };
    store.set(WEATHER_KEY, w);
    return w;
}
function showWeather(w) {
    const set = (id, v) => { const el = $(id); if (el) el.textContent = v; };
    set("temperature", `${Math.round(w.temp)}°C`); set("humidity", `${w.humidity}%`); set("rain", `${Number(w.rain).toFixed(1)} mm`);
    set("weatherStatus", `${w.label} - updated ${new Date(w.time).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`);
    set("condition", WMO(w.code).join(" "));
    const fc = $("forecast");
    if (fc && w.daily) fc.innerHTML = w.daily.time.map((t, i) => `<div class="fc-day"><b>${new Date(t).toLocaleDateString([], { weekday: "short" })}</b><span>${WMO(w.daily.weather_code[i])[1]}</span><span>${Math.round(w.daily.temperature_2m_max[i])}° / ${Math.round(w.daily.temperature_2m_min[i])}°</span><small>💧 ${w.daily.precipitation_probability_max[i] ?? 0}%</small></div>`).join("");
    renderRisk(w); renderDashboard();
}
async function renderRisk(w) {
    const target = $("riskList");
    if (!target || !w) return;
    const list = scoreRisk(w.temp, w.humidity, w.rain, await loadRules());
    const high = list.filter(r => r.level !== "Low");
    target.innerHTML = (high.length ? high : list.slice(0, 3)).map(r => `<div class="risk-item risk-${r.level.toLowerCase()}"><div><strong>${esc(r.crop)} - ${esc(r.disease)}</strong><p>${esc(r.tip)}</p></div><span class="sev sev-${r.level === "High" ? "high" : r.level === "Moderate" ? "moderate" : "none"}">${r.level} risk</span></div>`).join("");
    const adv = $("irrigationAdvice");
    if (adv) adv.textContent = w.rain > 1 || (w.daily?.precipitation_probability_max?.[0] ?? 0) >= 60 ? "Rain is likely - delay irrigation and check drainage." : w.temp >= 35 ? "Hot day - irrigate early morning or evening to cut evaporation." : "No rain expected - irrigate according to crop stage and soil dryness.";
}
async function locateAndLoad(btn) {
    const status = $("weatherStatus");
    if (!navigator.geolocation) { status.textContent = "Location is not available in this browser. Pick a city instead."; return; }
    btn.disabled = true; status.textContent = "Getting your location...";
    navigator.geolocation.getCurrentPosition(async p => {
        try { showWeather(await fetchWeather(p.coords.latitude, p.coords.longitude, "Your location")); } catch (e) { status.textContent = `${e.message}. Try again later.`; } finally { btn.disabled = false; }
    }, err => { status.textContent = err.code === 1 ? "Location permission denied. Pick a city instead." : "Could not determine your location."; btn.disabled = false; }, { timeout: 10000, maximumAge: 300000 });
}
const weatherButton = $("weatherButton"), citySelect = $("citySelect");
if (citySelect) citySelect.innerHTML = '<option value="">Or choose a city...</option>' + Object.keys(CITIES).map(c => `<option>${c}</option>`).join("");
if (weatherButton) weatherButton.addEventListener("click", () => locateAndLoad(weatherButton));
if (citySelect) citySelect.addEventListener("change", async () => {
    if (!citySelect.value) return;
    $("weatherStatus").textContent = "Loading...";
    try { showWeather(await fetchWeather(...CITIES[citySelect.value], citySelect.value)); } catch (e) { $("weatherStatus").textContent = e.message; }
});

/* ---------- Dashboard (computed from real scans + saved weather) ---------- */
function renderDashboard() {
    if (!$("healthScore")) return;
    const scans = readHistory(), w = store.get(WEATHER_KEY, null);
    const healthy = scans.filter(s => s.healthy).length, sick = scans.length - healthy;
    $("healthScore").textContent = scans.length ? `${Math.round(healthy / scans.length * 100)}%` : "--";
    $("healthNote").textContent = scans.length ? `${healthy} of ${scans.length} scans healthy` : "Run a scan to calculate";
    $("scanCount").textContent = scans.length;
    $("diseaseCount").textContent = sick;
    const counts = {};
    scans.filter(s => !s.healthy).forEach(s => { const k = `${s.crop !== "Unknown" ? s.crop + " - " : ""}${s.disease}`; counts[k] = (counts[k] || 0) + 1; });
    const rows = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 6), max = rows[0]?.[1] || 1;
    $("diseaseChart").innerHTML = rows.length ? rows.map(([k, v]) => `<div class="bar-row"><span>${esc(k)}</span><div class="bar-track"><div class="bar-fill" style="width:${v / max * 100}%"></div></div><b>${v}</b></div>`).join("") : '<p class="empty-history">No diseases detected yet - a good sign, or no scans so far.</p>';
    const alerts = [];
    const latest = scans.find(s => !s.healthy);
    if (latest && latest.severity === "High") alerts.push(["🚨", "High-severity disease detected", `${latest.crop} - ${latest.disease} found in your latest scans. Act quickly and consult an expert.`]);
    if (w) {
        const high = scoreRisk(w.temp, w.humidity, w.rain, RULES || []).filter(r => r.level === "High");
        $("riskLevel").textContent = high.length ? "High" : "Low";
        $("riskNote").textContent = high.length ? `${high[0].crop} ${high[0].disease} favoured` : `Based on ${w.label}`;
        high.slice(0, 2).forEach(r => alerts.push(["🌦", `${r.crop} ${r.disease} risk`, r.tip]));
        if (w.rain > 1) alerts.push(["💧", "Rain now", "Delay irrigation and check field drainage."]);
    }
    if (!alerts.length) alerts.push(["✅", "No active alerts", "Load weather and run scans to get personalised alerts."]);
    $("alertList").innerHTML = alerts.map(a => `<div class="alert-card"><h3>${a[0]} ${esc(a[1])}</h3><p>${esc(a[2])}</p></div>`).join("");
}
if ($("healthScore")) loadRules().then(renderDashboard);

/* ---------- Farm profile (editable, saved on device) ---------- */
const profileForm = $("profileForm");
if (profileForm) {
    const p = store.get(PROFILE_KEY, { name: "", crop: "Wheat", acres: "", place: "" });
    ["name", "crop", "acres", "place"].forEach(k => { profileForm.elements[k].value = p[k]; });
    profileForm.addEventListener("submit", e => { e.preventDefault(); store.set(PROFILE_KEY, Object.fromEntries(new FormData(profileForm))); $("profileSaved").textContent = "Saved on this device ✓"; });
}

/* ---------- Market prices (sample dataset) ---------- */
async function loadMarket() {
    const target = $("marketList");
    if (!target) return;
    try {
        const m = await (await fetch("data/market.json")).json();
        target.innerHTML = m.prices.map(p => `<div class="price-card">${esc(p.crop)}<span>₹${p.price.toLocaleString("en-IN")} / quintal <small class="${p.change >= 0 ? "up" : "down"}">${p.change >= 0 ? "▲" : "▼"} ${Math.abs(p.change)}%</small></span></div>`).join("");
        $("marketNote").textContent = `Sample prices (${m.updated}) for demonstration - connect Agmarknet/eNAM for live mandi data.`;
    } catch { target.innerHTML = "<p>Market data unavailable.</p>"; }
}
loadMarket();

/* ---------- Auto-load last weather + init ---------- */
(function init() {
    const saved = store.get(WEATHER_KEY, null);
    if (saved && (weatherButton || $("healthScore"))) { showWeather(saved); }
    refreshHistory(); checkBackend();
})();
