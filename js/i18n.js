/* Shared application-wide language selector and translation runtime. */
(function () {
  "use strict";
  const STORAGE_KEY = "agrivision.lang";
  const LANGUAGES = ["en", "mr", "hi"];
  const META = {
    en: { name: "English", html: "en" },
    mr: { name: "मराठी", html: "mr-IN" },
    hi: { name: "हिन्दी", html: "hi-IN" }
  };
  const BASE = new URL("../locales/", document.currentScript.src);
  const dictionaries = Object.create(null);
  const originalText = new WeakMap(), appliedText = new WeakMap();
  const originalAttrs = new WeakMap(), appliedAttrs = new WeakMap();
  const remoteJobs = new WeakMap();
  let language = readLanguage();
  let observer;

  function readLanguage() {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      return LANGUAGES.includes(saved) ? saved : "en";
    } catch (_) { return "en"; }
  }
  function keyOf(value) { return String(value ?? "").normalize("NFC").replace(/\s+/g, " ").trim(); }
  function localeName(code) { return META[code]?.html || META.en.html; }

  function matchTemplate(source, messages) {
    for (const [template, translated] of Object.entries(messages)) {
      if (!template.includes("{")) continue;
      const normalizedTemplate = keyOf(template);
      const escaped = normalizedTemplate.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\\\{[^}]+\\\}/g, "(.+?)");
      const match = keyOf(source).match(new RegExp(`^${escaped}$`));
      if (!match) continue;
      let index = 1;
      return translated.replace(/\{[^}]+\}/g, () => match[index++] ?? "");
    }
    return null;
  }
  function translate(source, target = language) {
    const key = keyOf(source);
    const localized = dictionaries[target]?.messages || {};
    if (Object.prototype.hasOwnProperty.call(localized, key)) return localized[key];
    const templated = matchTemplate(key, localized);
    if (templated !== null) return templated;
    return dictionaries.en?.messages?.[key] ?? key;
  }

  function skipText(node) {
    const parent = node.parentElement;
    return !parent || Boolean(parent.closest("script,style,noscript,textarea,[data-i18n-ignore]"));
  }
  function translateTextNode(node) {
    if (!node || skipText(node)) return;
    const current = node.nodeValue || "";
    const last = appliedText.get(node);
    if (last && current === last.value && last.language === language) return;
    const source = last && current === last.value ? (originalText.get(node) ?? current) : current;
    originalText.set(node, source);
    const leading = source.match(/^\s*/)?.[0] || "";
    const trailing = source.match(/\s*$/)?.[0] || "";
    const core = source.slice(leading.length, source.length - trailing.length || source.length);
    if (!keyOf(core)) return;
    const output = translate(core);
    if (language !== "en" && output === core && needsProviderTranslation(node)) {
      requestRemoteTranslation(node, source, language, leading, trailing);
      return;
    }
    const next = leading + output + trailing;
    if (next !== current) {
      appliedText.set(node, { value: next, language });
      node.nodeValue = next;
    } else appliedText.set(node, { value: current, language });
  }
  function needsProviderTranslation(node) {
    return Boolean(node.parentElement?.closest(".disease-guidance dd,.plant-disease-result>p,.risk-item strong span,.risk-item p,.alert-card h3,.alert-card p,.fc-day small,.price-card span"));
  }
  function requestRemoteTranslation(node, source, target, leading, trailing) {
    const prior = remoteJobs.get(node);
    if (prior && prior.source === source && prior.target === target) return;
    const pending = leading + translate("Translating...", target) + trailing;
    const job = { source, target, pending };
    remoteJobs.set(node, job);
    node.nodeValue = pending;
    appliedText.set(node, { value: pending, language: target });
    translateRemote(source, target).catch(() => translate("Translation unavailable in this language. Configure the translation service to view this report.", target))
      .then(output => {
        if (remoteJobs.get(node) !== job || language !== target || !node.isConnected) return;
        const value = leading + output + trailing;
        node.nodeValue = value;
        appliedText.set(node, { value, language: target });
      });
  }
  const ATTRIBUTES = ["placeholder", "title", "aria-label", "alt", "value"];
  function translateElementAttributes(element) {
    if (!(element instanceof Element) || element.closest("[data-i18n-ignore]")) return;
    for (const attr of ATTRIBUTES) {
      if (!element.hasAttribute(attr)) continue;
      let originals = originalAttrs.get(element);
      if (!originals) { originals = Object.create(null); originalAttrs.set(element, originals); }
      let applied = appliedAttrs.get(element);
      if (!applied) { applied = Object.create(null); appliedAttrs.set(element, applied); }
      const current = element.getAttribute(attr) || "";
      const prior = applied[attr];
      if (prior && current === prior.value && prior.language === language) continue;
      const source = prior && current === prior.value ? (originals[attr] ?? current) : current;
      originals[attr] = source;
      const output = translate(source);
      if (output !== current) element.setAttribute(attr, output);
      applied[attr] = { value: output, language };
    }
  }
  function apply(root = document) {
    if (!dictionaries.en) return;
    if (root.nodeType === Node.TEXT_NODE) { translateTextNode(root); return; }
    if (root instanceof Element) translateElementAttributes(root);
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) translateTextNode(node);
    if (root.querySelectorAll) root.querySelectorAll("*").forEach(translateElementAttributes);
  }

  function insertPicker() {
    const nav = document.querySelector("header nav");
    if (!nav || nav.querySelector("#app-language-picker")) return;
    const group = nav.querySelector(":scope > div");
    if (!group) return;
    const wrap = document.createElement("label");
    wrap.className = "app-language-picker";
    wrap.setAttribute("data-i18n-ignore", "");
    wrap.innerHTML = '<span data-picker-label></span><select id="app-language-picker" aria-label="Application language"><option value="en">English</option><option value="mr">मराठी</option><option value="hi">हिन्दी</option></select>';
    group.append(wrap);
    const picker = wrap.querySelector("select");
    picker.value = language;
    picker.addEventListener("change", () => setLanguage(picker.value));
    updatePickerLabel();
  }
  function updatePickerLabel() {
    const label = document.querySelector("[data-picker-label]");
    if (label) label.textContent = translate("Language");
    const picker = document.getElementById("app-language-picker");
    if (picker && picker.value !== language) picker.value = language;
  }
  function setLanguage(next) {
    if (!LANGUAGES.includes(next)) next = "en";
    language = next;
    try { localStorage.setItem(STORAGE_KEY, next); } catch (_) { /* preference can remain session-only */ }
    document.documentElement.lang = localeName(next);
    updatePickerLabel();
    apply(document);
    window.dispatchEvent(new CustomEvent("agrivision:languagechange", { detail: { language: next } }));
  }
  function missingTranslations(root = document, target = language) {
    const missing = new Set();
    if (target === "en") return [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) {
      if (skipText(node)) continue;
      if (node.parentElement?.closest("#krishi-panel,#krishi-fab")) continue;
      const current = node.nodeValue || "";
      const source = originalText.get(node) ?? current;
      const key = keyOf(source);
      if (/^(?:[\d.,%+:/\-]+|candidate-[a-z0-9_.-]+|(?:(?:plant|disease|health)\.[a-z0-9_.-]+|shared\.[a-z0-9_.@-]+)(?::\s*\d+)?)$/i.test(key)) continue;
      if (key && !(key in (dictionaries[target]?.messages || {})) && matchTemplate(key, dictionaries[target]?.messages || {}) === null) missing.add(key);
    }
    return [...missing].sort();
  }
  async function translateRemote(text, target = language) {
    if (target === "en") return text;
    const known = translate(text, target);
    if (known !== keyOf(text)) return known;
    const backend = window.AGRIVISION_API || ((location.protocol === "file:" || ["localhost", "127.0.0.1"].includes(location.hostname)) ? "http://127.0.0.1:8000" : location.origin);
    const response = await fetch(`${backend}/chat/translate`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, lang: target }), signal: AbortSignal.timeout(20000)
    });
    if (!response.ok) throw new Error("translation unavailable");
    return (await response.json()).text;
  }
  function audit(root = document) { return { language, missing: missingTranslations(root) }; }

  window.AgriVisionI18n = { languages: LANGUAGES.slice(), getLanguage: () => language, translate, translateRemote, setLanguage, audit, ready: null };
  window.AgriVisionI18n.ready = Promise.all(LANGUAGES.map(async code => {
    const response = await fetch(new URL(`${code}.json?v=i18n-4`, BASE), { cache: "no-cache" });
    if (!response.ok) throw new Error(`Could not load ${code} translations`);
    dictionaries[code] = await response.json();
  })).then(() => {
    document.documentElement.lang = localeName(language);
    insertPicker();
    apply(document);
    observer = new MutationObserver(records => records.forEach(record => {
      if (record.type === "characterData") translateTextNode(record.target);
      else record.addedNodes.forEach(node => apply(node));
      if (record.type === "attributes") translateElementAttributes(record.target);
    }));
    observer.observe(document.documentElement, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRIBUTES });
  }).catch(error => console.error("Application translations failed to load:", error));
})();
