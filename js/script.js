/* AgriVision AI - shared frontend logic (scan, history, weather + disease risk, dashboard) */
const LOCAL_API_HOST = ["localhost", "127.0.0.1"].includes(window.location.hostname);
const BACKEND_URL = window.AGRIVISION_API ||
    (window.location.protocol === "file:" || LOCAL_API_HOST
        ? "http://127.0.0.1:8000"
        : window.location.origin);
const HISTORY_KEY = "agrivision.scan-history.v2";
const WEATHER_KEY = "agrivision.weather.v1";
const CITIES = { Pune: [18.52, 73.86], Delhi: [28.61, 77.21], Bhopal: [23.26, 77.41], Ludhiana: [30.9, 75.86], Kolkata: [22.57, 88.36], Nagpur: [21.15, 79.09] };
const PROFILE_KEY = "agrivision.profile.v1";
const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const PLANT_HISTORY_KEY = "agrivision.plant-identification-history.v1";
const PLANT_IDENTIFIER_CLASSES = [
    { id: "plant.apple", name: "Apple" }, { id: "plant.maize", name: "Maize" },
    { id: "plant.soybean", name: "Soybean" }, { id: "plant.potato", name: "Potato" },
    { id: "plant.tomato", name: "Tomato" }, { id: "plant.grape", name: "Grapes" },
    { id: "plant.citrus", name: "Citrus" }, { id: "plant.blueberry", name: "Blueberry" },
    { id: "plant.cherry", name: "Cherry" }, { id: "plant.peach", name: "Peach" },
    { id: "plant.bell_pepper", name: "Bell Pepper" }, { id: "plant.raspberry", name: "Raspberry" },
    { id: "plant.squash", name: "Squash" }, { id: "plant.strawberry", name: "Strawberry" }
];
const DISEASE_CANDIDATE_PLANTS = new Set([
    "plant.apple", "plant.cherry", "plant.maize", "plant.grape", "plant.peach",
    "plant.bell_pepper", "plant.potato", "plant.strawberry", "plant.tomato"
]);
const $ = id => document.getElementById(id);
const appLocale = () => ({ en: "en-IN", mr: "mr-IN", hi: "hi-IN" }[window.AgriVisionI18n?.getLanguage?.() || "en"] || "en-IN");
const store = {
    get(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } },
    set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage full */ } }
};
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const readHistory = () => { const h = store.get(HISTORY_KEY, []); return Array.isArray(h) ? h : []; };
function inlineIcon(name, className = "inline-icon") {
    const shapes = {
        leaf: '<path d="M20 4c-8 0-14 4-14 11a5 5 0 0 0 5 5c7 0 9-8 9-16Z"/><path d="M4 21c2-5 6-8 12-11"/>',
        sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42"/>',
        cloud: '<path d="M6 18h11a4 4 0 0 0 .4-8A6.5 6.5 0 0 0 5 11a3.5 3.5 0 0 0 1 7Z"/>',
        rain: '<path d="M6 15h11a4 4 0 0 0 .4-8A6.5 6.5 0 0 0 5 8a3.5 3.5 0 0 0 1 7Z"/><path d="m8 18-1 3m6-3-1 3m6-3-1 3"/>',
        snow: '<path d="M12 2v20m8-15L4 17m16 0L4 7"/><path d="m9 4 3-2 3 2m-6 16 3 2 3-2M4 10l-1-3 3-1m12 12 3 1-1 3M4 14l-1 3 3 1m12-12 3-1-1-3"/>',
        storm: '<path d="M6 14h11a4 4 0 0 0 .4-8A6.5 6.5 0 0 0 5 7a3.5 3.5 0 0 0 1 7Z"/><path d="m13 14-3 5h4l-2 4 6-7h-4l2-2"/>',
        warning: '<path d="m12 3 9 17H3L12 3Z"/><path d="M12 9v4m0 3h.01"/>',
        water: '<path d="M12 3c-3 4-6 7-6 11a6 6 0 0 0 12 0c0-4-3-7-6-11Z"/><path d="M9 15a3 3 0 0 0 3 3"/>',
        chart: '<path d="M3 20h18M6 16v-5m6 5V5m6 11v-8"/>'
    };
    return `<svg class="${className}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${shapes[name] || shapes.leaf}</svg>`;
}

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
            <div class="history-meta"><strong>${esc(Number(s.confidence).toFixed(1))}%</strong><time>${new Date(s.createdAt).toLocaleString(appLocale())}</time></div>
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
        const label = $("plantScanHistory")
            ? "Plant identification API connected"
            : `AI service connected${h.mode === "demo" ? " (demo mode)" : h.loaded ? "" : " - model loading"}`;
        status.innerHTML = `<span class="status-dot"></span><span>${label}</span>`;
    } catch {
        status.classList.remove("is-online");
        status.innerHTML = '<span class="status-dot"></span><span>AI service offline. Start the backend on port 8000.</span>';
    }
}

/* ---------- Upload + analysis ---------- */
const cropImage = $("cropImage"), previewImage = $("previewImage"), scanBtn = $("scanBtn"), result = $("result"), dropZone = $("dropZone");
let selectedFile = null, lang = window.AgriVisionI18n?.getLanguage() || store.get("agrivision.lang", "en");

window.addEventListener("agrivision:languagechange", event => {
    lang = event.detail?.language || "en";
    refreshHistory();
    renderPlantHistory();
    const savedWeather = store.get(WEATHER_KEY, null);
    if (savedWeather) showWeather(savedWeather); else renderDashboard();
    loadMarket();
});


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
    const reject = (title, message) => {
        selectedFile = null;
        scanBtn.disabled = true;
        if (previewImage.dataset.objectUrl) URL.revokeObjectURL(previewImage.dataset.objectUrl);
        previewImage.removeAttribute("src");
        previewImage.dataset.objectUrl = "";
        previewImage.style.display = "none";
        result.innerHTML = `<h2>${esc(title)}</h2><p>${esc(message)}</p>`;
    };
    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
        reject("Unsupported image", "Please select a JPG, PNG, or WEBP file."); return;
    }
    if (!file.size) { reject("Empty image", "Choose a non-empty image file."); return; }
    if (file.size > MAX_IMAGE_BYTES) { reject("Image is too large", "Choose an image no larger than 10 MB."); return; }
    selectedFile = file;
    if (previewImage.dataset.objectUrl) URL.revokeObjectURL(previewImage.dataset.objectUrl);
    const url = URL.createObjectURL(file);
    previewImage.src = url; previewImage.dataset.objectUrl = url; previewImage.style.display = "block";
    scanBtn.disabled = false;
    result.innerHTML = `<h2>Image ready to identify</h2><p>${esc(file.name)} - ${(file.size / 1048576).toFixed(2)} MB</p><p>Select Identify Plant when you are ready.</p>`;
}

function renderPlantHistory() {
    const targets = [$("plantScanHistory"), $("dashboardPlantHistory")].filter(Boolean);
    if (!targets.length) return;
    const entries = store.get(PLANT_HISTORY_KEY, []);
    if (!Array.isArray(entries) || !entries.length) {
        targets.forEach(target => { target.innerHTML = '<p class="empty-history">No plant identifications are saved in this browser.</p>'; });
        return;
    }
    const content = entries.slice(0, 8).map(item => `
        <article class="history-item">
            ${item.thumb ? `<img class="history-thumb" src="${esc(item.thumb)}" alt="">` : `<span class="history-icon">${inlineIcon("leaf")}</span>`}
            <div class="history-copy"><strong>${esc(item.plantName)}</strong><span>${esc(item.fileName || "Leaf image")} · Plant identification only</span></div>
            <div class="history-meta"><strong>${(Number(item.confidence) * 100).toFixed(1)}%</strong><time>${new Date(item.createdAt).toLocaleString(appLocale())}</time></div>
        </article>`).join("");
    targets.forEach(target => { target.innerHTML = content; });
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
            <div class="rx-num">OK</div>
            <div class="rx-body"><strong>${hi ? "फसल स्वस्थ है!" : "Crop looks healthy!"}</strong>
            <p>${esc(hi ? d.treatment_hi : d.treatment)}</p></div>
        </div>
        ${fertText ? step("1", inlineIcon("leaf"), hi ? "खाद सुझाव" : "Fertilizer advice", fertText) : ""}
    ` : `
        ${step("1", inlineIcon("warning"), hi ? "लक्षण" : "Symptoms", d.symptoms)}
        ${step("2", inlineIcon("leaf"), hi ? "रासायनिक उपचार" : "Chemical treatment", hi ? d.treatment_hi : d.treatment)}
        ${step("3", inlineIcon("water"), hi ? "खाद व पोषण (फर्टिलाइज़र)" : "Fertilizer & nutrients", fertText)}
        ${step("4", inlineIcon("leaf"), hi ? "जैविक / कम लागत विकल्प" : "Organic / low-cost option", d.organic)}
        ${step("5", inlineIcon("chart"), hi ? "भविष्य में रोकथाम" : "Prevention", d.prevention)}
    `;

    result.innerHTML = `
        <div class="result-top">
            <span class="badge">${hi ? "विश्लेषण पूर्ण" : "ANALYSIS COMPLETE"}</span>
            <div class="result-tools">
                <button type="button" class="text-button" id="langBtn">${hi ? "English" : "हिन्दी"}</button>
                <button type="button" class="text-button" id="printBtn">${hi ? "PDF सहेजें" : "Save PDF"}</button>
                <button type="button" class="text-button" id="waBtn">WhatsApp</button>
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

        ${d.low_confidence ? `<div class="warn-box">${hi ? "विश्वास कम है। पत्ती की साफ़, पास से, अच्छी रोशनी में फोटो लें।" : "Low confidence — retake: one leaf, close-up, good daylight, plain background."}</div>` : ""}

        <div class="rx-card">
            <h3 class="rx-title">${hi ? "उपचार योजना" : "Treatment Plan"}</h3>
            <div class="rx-steps">${rxSteps}</div>
            <p class="rx-disclaimer">${hi ? "यह AI स्क्रीनिंग है। उपचार से पहले स्थानीय कृषि विशेषज्ञ / कृषि विज्ञान केंद्र से पुष्टि करें।" : "AI screening only — confirm treatment and dosage with your local agriculture expert / Krishi Vigyan Kendra."}</p>
        </div>

        <div class="alt-list"><strong>${hi ? "अन्य संभावनाएं" : "Other possibilities"}</strong>${top}</div>

        <div class="heatmap-card">
            <strong>${hi ? "रोग-क्षेत्र हीटमैप" : "Disease-region heatmap"}</strong>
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
        const msg = `AgriVision AI - Crop Report\n\n` +
            `Crop: ${d.crop}\n` +
            `Disease: ${isHi ? d.name_hi : d.disease}\n` +
            `Severity: ${sevLabel}\n` +
            `Confidence: ${Number(d.confidence).toFixed(1)}%\n\n` +
            `Treatment:\n${isHi ? d.treatment_hi : d.treatment}\n\n` +
            `Fertilizer & nutrients:\n${isHi ? d.fertilizer_hi : d.fertilizer}\n\n` +
            `Organic option:\n${d.organic}\n\n` +
            `Confirm with your local agriculture expert / Krishi Vigyan Kendra before applying any treatment.\n\n` +
            `Scan more at: http://127.0.0.1:5500/ai.html`;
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
if (previewImage) previewImage.addEventListener("error", () => {
    if (!selectedFile) return;
    selectedFile = null;
    scanBtn.disabled = true;
    result.innerHTML = "<h2>Could not preview this image</h2><p>The selected file may be corrupt. Choose another JPG, PNG, or WEBP image.</p>";
});
if (dropZone) {
    ["dragenter", "dragover"].forEach(n => dropZone.addEventListener(n, e => { e.preventDefault(); dropZone.classList.add("is-dragging"); }));
    ["dragleave", "drop"].forEach(n => dropZone.addEventListener(n, e => { e.preventDefault(); dropZone.classList.remove("is-dragging"); }));
    dropZone.addEventListener("drop", e => setImage(e.dataTransfer.files[0]));
}
if (scanBtn) scanBtn.addEventListener("click", async () => {
    const file = selectedFile || cropImage?.files[0];
    if (!file) return;
    scanBtn.disabled = true;
    scanBtn.textContent = "Analyzing leaf...";
    result.setAttribute("aria-busy", "true");
    result.innerHTML = '<h2>Analyzing one image</h2><p>Identifying the plant, then checking disease coverage for this local demo...</p><div class="loading-bar" role="progressbar" aria-label="Plant and disease analysis in progress"></div>';
    const scannerMessage = $("scannerMessage"), scanProgress = $("scanProgress");
    if (scannerMessage) scannerMessage.textContent = "Running plant identification and checking local disease-demo availability...";
    if (scanProgress) scanProgress.hidden = false;
    try {
        const form = new FormData();
        form.append("file", file);
        const response = await fetch(BACKEND_URL.replace(/\/$/, "") + "/route-predict", {
            method: "POST", body: form, signal: AbortSignal.timeout(90000)
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || "Leaf analysis failed (" + response.status + ").");
        const expectedIds = new Set(PLANT_IDENTIFIER_CLASSES.map(plant => plant.id));
        const probabilities = data.plant_predictions;
        if (data.routing_decision !== "unknown_plant" &&
            (!Array.isArray(probabilities) || probabilities.length !== PLANT_IDENTIFIER_CLASSES.length ||
             new Set(probabilities.map(item => item.plant_id)).size !== expectedIds.size ||
             probabilities.some(item => !expectedIds.has(item.plant_id)))) {
            throw new Error("The backend plant class mapping does not match this 14-class scanner.");
        }
        if (Array.isArray(probabilities) && probabilities.some(item =>
            !Number.isFinite(Number(item.probability)) || Number(item.probability) < 0 || Number(item.probability) > 1)) {
            throw new Error("The model returned an invalid plant confidence.");
        }
        const candidateId = data.plant_id || data.plant_candidate_id;
        const plantMeta = PLANT_IDENTIFIER_CLASSES.find(item => item.id === candidateId);
        const plantName = data.plant_name || (plantMeta && plantMeta.name) || "Uncertain plant";
        const imageSrc = previewImage?.src || "";
        const probabilityRows = (probabilities || []).map(item => {
            const percent = Number(item.probability) * 100;
            return '<li class="plant-probability-row"><div class="plant-probability-label"><span>' + esc(item.plant_name) +
                '</span><strong>' + percent.toFixed(1) + '%</strong></div><div class="plant-probability-track"><span style="width:' +
                percent.toFixed(2) + '%"></span></div></li>';
        }).join("");
        let diseaseSummary;
        if (data.routing_decision === "routed") {
            const kind = data.health_status === "healthy" ? "Healthy result" : "Predicted disease";
            const mode = data.inference_mode === "local_candidate_demo"
                ? "Local demo candidate — not approved or active"
                : "Approved active model";
            diseaseSummary = '<span class="badge">' + esc(mode) + '</span><br>' + kind + ": " + esc(data.label_name) + " (" +
                (Number(data.disease_confidence) * 100).toFixed(1) + "%; model " + esc(data.model_version) + ").";
        } else if (data.routing_decision === "low_disease_confidence") {
            diseaseSummary = "The disease model was uncertain. No disease or healthy label was returned.";
        } else if (data.routing_decision === "low_identification_confidence") {
            diseaseSummary = "Plant identity is uncertain. Disease analysis was not run.";
        } else if (data.disease_model_status === "candidate_not_active") {
            diseaseSummary = "Disease coverage exists for " + esc(plantName) + ", but model " +
                esc(data.model_version || "") + " is a candidate awaiting authorized approval and activation. No diagnosis was returned.";
        } else if (data.disease_coverage_supported) {
            diseaseSummary = "A compatible disease model is not currently available for an approved prediction. No diagnosis was returned.";
        } else {
            diseaseSummary = "Disease detection is unsupported for " + esc(plantName) + ". The disease model covers nine plants only.";
        }
        let guidanceHtml = "";
        if (data.routing_decision === "routed" && data.health_status === "healthy") {
                guidanceHtml = '<div class="disease-guidance"><h3>Health guidance</h3><p>The model returned a healthy class. No disease-specific treatment is indicated by this result. Continue routine observation; this is not a field inspection.</p></div>';
        } else if (data.routing_decision === "routed") {
            const guidance = data.guidance || {};
            if (guidance.available) {
                const value = (label, text) => '<div><dt>' + label + '</dt><dd>' + (text ? esc(text) : 'Not recorded in the project knowledge base.') + '</dd></div>';
                const sourceItems = Array.isArray(guidance.sources) ? guidance.sources : [];
                const sourcesHtml = sourceItems.length ? '<div class="guidance-sources"><h4>Sources</h4><ul>' +
                    sourceItems.map(source => {
                        const url = typeof source.url === 'string' && /^https:\/\//i.test(source.url) ? source.url : '';
                        return '<li>' + esc(source.name || 'Agricultural reference') + (url ? ' — <a href="' + esc(url) + '" target="_blank" rel="noopener noreferrer">Open reference</a>' : '') + '</li>';
                    }).join('') + '</ul></div>' : '';
                guidanceHtml = '<div class="disease-guidance"><h3>Symptoms, prevention and treatment</h3>' +
                    '<p>Information is summarized from the agricultural references below. Confirm the diagnosis and locally appropriate actions with an agricultural extension professional. Follow current product labels.</p>' +
                    '<dl>' + value('Symptoms', guidance.symptoms) + value('Causes', guidance.causes) +
                    value('Prevention', guidance.prevention) + value('Treatment', guidance.treatment) +
                    '</dl>' + sourcesHtml + '</div>';
            } else {
                guidanceHtml = '<div class="disease-guidance"><h3>Symptoms, causes, prevention and treatment</h3><p>No matching verified guidance is available in the project knowledge base for this class. The classifier label alone is not a treatment recommendation; consult a local agricultural expert.</p></div>';
            }
        }
        try {
            sessionStorage.setItem("agrivision.latest-disease-report.v1", JSON.stringify({
                plantName, routingDecision: data.routing_decision, healthStatus: data.health_status,
                labelName: data.label_name || "", summary: diseaseSummary.replace(/<[^>]*>/g, " "),
                guidance: data.guidance || { available: false }
            }));
        } catch (_) { /* The visible diagnosis remains available if browser storage is disabled. */ }
        const plantConfidence = Number(data.plant_confidence);
        const plantUncertain = data.routing_decision === "low_identification_confidence";
        result.innerHTML =
            '<div class="plant-result-layout">' +
              (imageSrc ? '<img class="identification-result-image" src="' + esc(imageSrc) + '" alt="Uploaded leaf image">' : "") +
              '<div class="plant-result-main"><span class="badge">Plant model ' + esc(data.plant_model_status || "candidate") + '</span>' +
              '<p class="plant-result-kicker">' + (plantUncertain ? "Plant suggestion only" : "Identified plant") + '</p>' +
              '<h2>' + esc(plantName) + '</h2><p class="plant-result-id">' + esc(data.plant_id || data.plant_candidate_id || "No accepted plant class") + '</p>' +
              '<div class="plant-result-confidence"><span>' + (plantUncertain ? "Uncertain plant confidence" : "Plant confidence") +
              '</span><strong>' + (Number.isFinite(plantConfidence) ? (plantConfidence * 100).toFixed(1) + "%" : "Unavailable") + '</strong></div>' +
              '<p class="plant-model-version">Model ' + esc(data.plant_model_id || "") + " / " + esc(data.plant_model_version || "") + '</p></div></div>' +
            '<section class="plant-disease-result" aria-label="Disease classification result"><h3>Leaf health</h3><p>' + diseaseSummary +
            '</p>' + guidanceHtml + '</section>' +
            (probabilityRows ? '<section class="plant-probabilities" aria-label="Probabilities for all 14 plant classes"><h3>Plant class probabilities</h3><ol>' + probabilityRows + '</ol></section>' : "") +
            '<p class="plant-identification-disclaimer">Candidate models use PlantVillage images. This 14-class plant model cannot reliably identify plants outside its trained classes; field performance has not been established.</p>';
        const stored = store.get(PLANT_HISTORY_KEY, []);
        const history = Array.isArray(stored) ? stored : [];
        if (data.plant_id) {
            const thumb = await makeThumb(file);
            history.unshift({ plantId: data.plant_id, plantName: plantName,
                confidence: Number(data.plant_confidence), modelVersion: data.plant_model_version,
                fileName: file.name, thumb, createdAt: new Date().toISOString() });
            store.set(PLANT_HISTORY_KEY, history.slice(0, 50));
            renderPlantHistory();
        }
        if (scannerMessage) scannerMessage.textContent =
            (plantUncertain ? "Uncertain plant" : "Identified " + plantName) + " - " + (data.plant_model_version || "");
    } catch (error) {
        let message = error.message || "Could not analyze this image.";
        if (error.name === "AbortError" || error.name === "TimeoutError") message = "The request timed out. Check the backend and try again.";
        else if (error instanceof TypeError) message = "Could not connect to the backend. Start FastAPI on port 8000 and retry.";
        result.innerHTML = "<h2>Could not analyze this image</h2><p>" + esc(message) + "</p><p>No plant or disease result was generated.</p>";
        if (scannerMessage) scannerMessage.textContent = "Leaf analysis failed";
    } finally {
        result.setAttribute("aria-busy", "false");
        if (scanProgress) scanProgress.hidden = true;
        scanBtn.disabled = !selectedFile;
        scanBtn.textContent = "Analyze leaf";
    }
});

renderPlantHistory();
const clearPlantHistory = $("clearPlantHistory");
if (clearPlantHistory) clearPlantHistory.addEventListener("click", () => {
    if (confirm("Clear saved plant identifications from this browser?")) {
        localStorage.removeItem(PLANT_HISTORY_KEY);
        renderPlantHistory();
    }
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
    const history = store.get(PLANT_HISTORY_KEY, []);
    const plantScans = Array.isArray(history) ? history : [];
    const weather = store.get(WEATHER_KEY, null);
    const plantCounts = {};
    plantScans.forEach(scan => {
        const match = PLANT_IDENTIFIER_CLASSES.find(plant => plant.id === scan.plantId);
        const name = scan.plantName || (match && match.name);
        if (name) plantCounts[name] = (plantCounts[name] || 0) + 1;
    });
    const classesSeen = Object.keys(plantCounts).length;
    $("scanCount").textContent = plantScans.length;
    $("healthScore").textContent = classesSeen;
    $("healthNote").textContent = classesSeen ? classesSeen + " distinct plant classes in local history" : "Identify a plant to start your local activity log";
    $("diseaseCount").textContent = "None";
    const chart = $("plantActivityChart");
    if (chart) {
        const rows = Object.entries(plantCounts).sort((left, right) => right[1] - left[1]).slice(0, 8);
        const max = rows[0] ? rows[0][1] : 1;
        chart.innerHTML = rows.length
            ? rows.map(([name, count]) => '<div class="bar-row"><span>' + esc(name) + '</span><div class="bar-track"><div class="bar-fill" style="width:' + (count / max * 100) + '%"></div></div><b>' + count + '</b></div>').join("")
            : '<p class="empty-history">No plant identifications saved in this browser.</p>';
    }
    const alerts = [];
    if (!Array.isArray(RULES) || !RULES.length) {
        $("riskLevel").textContent = "Unavailable";
        $("riskNote").textContent = "Local crop-risk rules could not be loaded";
        alerts.push(["warning", "Risk rules unavailable", "Weather can load, but rule-based crop-risk signals cannot be calculated."]);
        $("alertList").innerHTML = alerts.map(([icon, title, message]) =>
            '<article class="alert-card"><span class="icon-badge">' + inlineIcon(icon) + '</span><h3>' + esc(title) + '</h3><p>' + esc(message) + '</p></article>'
        ).join("");
        return;
    }
    if (weather) {
        const rankedRisks = scoreRisk(weather.temp, weather.humidity, weather.rain, RULES || []);
        const high = rankedRisks.filter(rule => rule.level === "High");
        $("riskLevel").textContent = high.length ? "High" : rankedRisks.some(rule => rule.level === "Moderate") ? "Moderate" : "Low";
        $("riskNote").textContent = high.length ? high[0].crop + " conditions" : "Weather for " + weather.label;
        high.slice(0, 2).forEach(rule => alerts.push(["warning", rule.crop + " risk signal", rule.tip]));
        if (weather.rain > 1) alerts.push(["water", "Rain reported", "Check field drainage and review irrigation needs."]);
    } else {
        $("riskLevel").textContent = "--";
        $("riskNote").textContent = "Load weather to view rule-based signals";
    }
    if (!alerts.length) alerts.push(["chart", "No elevated weather signals", "Load a forecast for the current rule-based field summary."]);
    $("alertList").innerHTML = alerts.map(([icon, title, message]) =>
        '<article class="alert-card"><span class="icon-badge">' + inlineIcon(icon) + '</span><h3>' + esc(title) + '</h3><p>' + esc(message) + '</p></article>'
    ).join("");
}
if ($("healthScore")) loadRules().then(renderDashboard);

/* ---------- Genuine plant identifier monitoring (separate from local and disease history) ---------- */
function renderMonitoringBars(target, values, maxValue, labelFor = value => value) {
    if (!target) return;
    const rows = Object.entries(values || {});
    if (!rows.length) {
        target.innerHTML = '<p class="monitoring-empty">No plant classes are registered for this model version.</p>';
        return;
    }
    target.innerHTML = rows.map(([key, count]) => {
        const safeCount = Number.isFinite(Number(count)) ? Number(count) : 0;
        const width = maxValue > 0 ? safeCount / maxValue * 100 : 0;
        return `<div class="monitoring-bar-row"><span>${esc(labelFor(key))}</span><div class="monitoring-bar-track"><div class="monitoring-bar-fill" style="width:${width.toFixed(1)}%"></div></div><b>${safeCount}</b></div>`;
    }).join("");
}

async function loadPlantMonitoring() {
    const state = $("plantMonitoringStatus"), content = $("plantMonitoringContent");
    if (!state || !content) return;
    try {
        const response = await fetch(`${BACKEND_URL.replace(/\/$/, "")}/plant-identification/monitoring`, {
            signal: AbortSignal.timeout(8000)
        });
        if (!response.ok) throw new Error(`Monitoring endpoint returned ${response.status}.`);
        const stats = await response.json();
        if (stats.task_type !== "plant_identification") throw new Error("Monitoring response task type did not match.");
        $("monitoringTotal").textContent = stats.total_genuine_predictions ?? 0;
        $("monitoringFailures").textContent = stats.failed_request_count ?? 0;
        $("monitoringAbstentions").textContent = stats.abstention_count ?? 0;
        $("monitoringLatency").textContent = Number.isFinite(stats.average_inference_latency_ms)
            ? `${stats.average_inference_latency_ms.toFixed(1)} ms` : "Unavailable";
        $("monitoringConfidence").textContent = Number.isFinite(stats.average_confidence)
            ? `${(stats.average_confidence * 100).toFixed(1)}%` : "Unavailable";
        $("monitoringModelId").textContent = stats.model_id || "Unavailable";
        $("monitoringModelVersion").textContent = stats.model_version || "Unavailable";
        $("monitoringModelStatus").textContent = stats.approval_status || "Unavailable";
        const classCounts = stats.prediction_counts_by_plant_class || {};
        const classMax = Math.max(0, ...Object.values(classCounts).map(Number));
        const confidenceCounts = stats.confidence_distribution || {};
        const confidenceMax = Math.max(0, ...Object.values(confidenceCounts).map(Number));
        if (stats.total_genuine_predictions > 0) {
            renderMonitoringBars($("monitoringClassCounts"), classCounts, classMax, key => {
                const match = PLANT_IDENTIFIER_CLASSES.find(plant => plant.id === key);
                return match ? match.name : key;
            });
            renderMonitoringBars($("monitoringConfidenceDistribution"), confidenceCounts, confidenceMax,
                key => `${key} confidence`);
        } else {
            $("monitoringClassCounts").innerHTML = '<p class="monitoring-empty">No genuine production predictions to summarize yet.</p>';
            $("monitoringConfidenceDistribution").innerHTML = '<p class="monitoring-empty">Confidence distribution is unavailable until a genuine prediction is recorded.</p>';
        }
        state.textContent = stats.monitoring_status === "log_unavailable"
            ? "Monitoring log is unavailable; counts may be incomplete."
            : stats.collection_status === "disabled_no_active_model"
                ? "No active approved plant model is serving predictions. Candidate and test predictions are excluded from production monitoring."
            : !stats.collection_enabled
                ? "Monitoring collection is disabled in the current demo, test, or configured environment. Previously recorded production data, if any, is shown."
            : stats.total_genuine_predictions
                ? "Showing genuine production plant-identification requests for this model version."
                : stats.failed_request_count
                    ? "No successful genuine predictions yet; failed requests are tracked separately."
                    : "No genuine production predictions have been recorded for this model version yet.";
        content.hidden = false;
    } catch (error) {
        state.textContent = "Production monitoring is currently unavailable. Local browser history remains available below.";
    }
}
loadPlantMonitoring();

async function loadModelDrift() {
    const state = $("modelDriftStatus"), target = $("modelDriftReports");
    if (!state || !target) return;
    try {
        const response = await fetch(`${BACKEND_URL.replace(/\/$/, "")}/model/monitoring/drift`, {
            signal: AbortSignal.timeout(8000)
        });
        if (!response.ok) throw new Error(`Drift endpoint returned ${response.status}.`);
        const report = await response.json();
        if (report.status === "reference_unavailable") {
            state.textContent = "The validation reference is unavailable; drift values are not calculated.";
            return;
        }
        if (!Array.isArray(report.models) || report.models.length === 0) {
            state.textContent = report.no_active_models_message || "No active model has enough production events for drift monitoring.";
            return;
        }
        target.innerHTML = report.models.map(model => {
            const features = model.data_drift?.features || {};
            const rows = Object.entries(features).map(([name, item]) =>
                `<li>${esc(name.replaceAll("_", " "))}: PSI ${Number(item.psi).toFixed(3)} (${esc(item.status)})</li>`
            ).join("");
            const prediction = model.prediction_drift;
            return `<article class="drift-model-card"><h3>${esc(model.task_type.replaceAll("_", " "))}</h3>` +
                `<p><code>${esc(model.model_id)}</code> · ${esc(model.model_version)} · ${Number(model.production_event_count) || 0} events</p>` +
                `<p>Prediction distribution PSI: ${Number.isFinite(prediction?.psi) ? prediction.psi.toFixed(3) : "Unavailable"} (${esc(prediction?.status || "unavailable")})</p>` +
                `<ul>${rows || "<li>Image input drift unavailable for this event window.</li>"}</ul>` +
                `<p>Performance: unavailable without verified labels.</p></article>`;
        }).join("");
        state.textContent = report.models.every(model => model.status === "insufficient_production_data")
            ? "Reference distributions are ready. Production drift remains unavailable until each active model has the required genuine event window."
            : "Drift summaries are versioned. Distribution changes do not establish performance loss.";
    } catch (_error) {
        state.textContent = "Drift monitoring is currently unavailable; no drift conclusion was calculated.";
    }
}
loadModelDrift();

async function loadLocalDemoMonitoring() {
    const state = $("localDemoMonitoringStatus"), content = $("localDemoMonitoringContent");
    if (!state || !content) return;
    try {
        const response = await fetch(`${BACKEND_URL.replace(/\/$/, "")}/model/monitoring/local-demo`, {
            signal: AbortSignal.timeout(8000)
        });
        if (!response.ok) throw new Error("Local demo monitoring endpoint unavailable.");
        const report = await response.json();
        if (report.status !== "enabled") {
            state.textContent = "Local disease demo is disabled. Demo statistics remain separate from production records.";
            return;
        }
        $("localDemoPredictionCount").textContent = String(report.prediction_count || 0);
        $("localDemoFailureCount").textContent = String(report.failure_count || 0);
        $("localDemoModelVersions").textContent = (report.model_versions || []).join(" · ") || "No disease model version recorded yet.";
        const renderCounts = (counts, target) => {
            const entries = Object.entries(counts || {});
            target.innerHTML = entries.length
                ? '<ul>' + entries.map(([key, count]) => '<li>' + esc(key) + ': ' + Number(count) + '</li>').join("") + '</ul>'
                : '<p class="monitoring-empty">No local demo predictions recorded yet.</p>';
        };
        renderCounts(report.plant_counts, $("localDemoPlantCounts"));
        renderCounts(report.label_counts, $("localDemoLabelCounts"));
        state.textContent = report.readable
            ? "Local demonstration records only; these counts are excluded from production monitoring and model performance claims."
            : "The local demo monitoring log could not be read.";
        content.hidden = false;
    } catch (_error) {
        state.textContent = "Local demo monitoring is unavailable; no production statistics are affected.";
    }
}
loadLocalDemoMonitoring();

/* ---------- Farm profile (editable, saved on device) ---------- */
const profileForm = $("profileForm");
if (profileForm) {
    const p = store.get(PROFILE_KEY, { name: "", crop: "Wheat", acres: "", place: "" });
    ["name", "acres", "place"].forEach(k => { profileForm.elements[k].value = p[k]; });
    const cropControl = profileForm.elements.crop;
    cropControl.value = p.crop;
    if (cropControl.selectedIndex < 0) cropControl.selectedIndex = 0;
    profileForm.addEventListener("submit", e => { e.preventDefault(); store.set(PROFILE_KEY, Object.fromEntries(new FormData(profileForm))); $("profileSaved").textContent = "Saved on this device."; });
}

/* ---------- Market prices (sample dataset) ---------- */
async function loadMarket() {
    const target = $("marketList");
    if (!target) return;
    try {
        const m = await (await fetch("data/market.json")).json();
        target.innerHTML = m.prices.map(p => `<div class="price-card">${esc(p.crop)}<span>INR ${p.price.toLocaleString(appLocale())} / quintal <small class="${p.change >= 0 ? "up" : "down"}">${p.change >= 0 ? "Up" : "Down"} ${Math.abs(p.change)}%</small></span></div>`).join("");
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
