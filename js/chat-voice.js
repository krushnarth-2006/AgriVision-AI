/* Voice output controller kept separate so language selection and failure paths can be tested. */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.KrishiSaathiVoice = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  function selectVoice(voices, locale) {
    const expected = locale.toLowerCase();
    const exact = voices.find(voice => voice.lang && voice.lang.toLowerCase() === expected);
    if (exact) return exact;
    // Restore the original English behavior: Chrome installations often have
    // en-US but no en-IN voice. Keep the utterance locale aligned to the
    // selected voice below so this fallback remains English speech.
    if (expected === "en-in") {
      return voices.find(voice => voice.lang && voice.lang.toLowerCase().startsWith("en-")) || null;
    }
    return null;
  }

  function createVoiceController(options) {
    const synth = options.synth;
    const Utterance = options.Utterance;
    const locale = options.locale;
    const status = options.status || function () {};
    let current = null;
    let currentFallback = null;
    let generation = 0;

    function getVoices(timeoutMs) {
      if (!synth || typeof synth.getVoices !== "function") return Promise.resolve([]);
      const ready = synth.getVoices() || [];
      if (ready.length) return Promise.resolve(ready);
      return new Promise(resolve => {
        let settled = false;
        const finish = () => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          if (synth.removeEventListener) synth.removeEventListener("voiceschanged", changed);
          resolve(synth.getVoices() || []);
        };
        const changed = () => { if ((synth.getVoices() || []).length) finish(); };
        const timer = setTimeout(finish, timeoutMs || 1600);
        if (synth.addEventListener) synth.addEventListener("voiceschanged", changed);
        else {
          const previous = synth.onvoiceschanged;
          synth.onvoiceschanged = function (event) {
            if (typeof previous === "function") previous.call(synth, event);
            changed();
          };
        }
      });
    }

    async function speak(text, language) {
      const request = ++generation;
      const target = locale[language];
      if (!target || !text) return false;
      const canSynthesize = synth && typeof synth.speak === "function" && typeof Utterance === "function";
      if (synth && (current || synth.speaking || synth.pending)) synth.cancel();
      current = null;
      if (currentFallback && currentFallback.stop) currentFallback.stop();
      currentFallback = null;
      const voice = canSynthesize ? selectVoice(await getVoices(options.voiceWaitMs), target) : null;
      if (request !== generation) return false;
      if (!voice) {
        if (typeof options.fallbackSpeak === "function") {
          try {
            const playback = await options.fallbackSpeak(text, language);
            if (request !== generation) { playback && playback.stop && playback.stop(); return false; }
            currentFallback = playback || null;
            if (playback && playback.start) await playback.start();
            if (request !== generation) { playback && playback.stop && playback.stop(); currentFallback = null; return false; }
            status("speaking", language);
            if (playback && playback.done && typeof playback.done.then === "function") {
              playback.done.then(() => { if (request === generation) { currentFallback = null; status("ready", language); } })
                .catch(() => { if (request === generation) { currentFallback = null; status("failed", language); } });
            }
            return true;
          } catch (_) {
            if (request === generation) {
              if (currentFallback && currentFallback.stop) currentFallback.stop();
              currentFallback = null;
              status("failed", language);
            }
            return false;
          }
        }
        status(canSynthesize ? "missing" : "unsupported", language);
        return false;
      }

      const utterance = new Utterance(text);
      utterance.lang = voice.lang || target;
      utterance.voice = voice;
      utterance.rate = 0.94;
      current = utterance;
      utterance.onstart = () => { if (current === utterance) status("speaking", language); };
      utterance.onend = () => { if (current === utterance) { current = null; status("ready", language); } };
      utterance.onerror = event => {
        if (current !== utterance) return;
        current = null;
        status(event && event.error === "not-allowed" ? "gesture" : "failed", language);
      };
      try {
        synth.speak(utterance);
        return true;
      } catch (_) {
        current = null;
        status("failed", language);
        return false;
      }
    }

    function stop() {
      generation++;
      if (synth && (current || synth.speaking || synth.pending)) synth.cancel();
      if (currentFallback && currentFallback.stop) currentFallback.stop();
      currentFallback = null;
      current = null;
    }

    return { speak, stop, getVoices: () => getVoices(options.voiceWaitMs), get speaking() { return !!current || !!currentFallback; } };
  }

  return { createVoiceController, selectVoice };
});
