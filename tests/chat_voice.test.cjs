const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const { createVoiceController, selectVoice } = require("../js/chat-voice.js");

class FakeUtterance {
  constructor(text) { this.text = text; }
}

function makeSynth(voices) {
  const listeners = new Set();
  return {
    voices, spoken: [], cancels: 0, speaking: false, pending: false,
    getVoices() { return this.voices; },
    addEventListener(name, fn) { if (name === "voiceschanged") listeners.add(fn); },
    removeEventListener(name, fn) { if (name === "voiceschanged") listeners.delete(fn); },
    speak(utterance) { this.spoken.push(utterance); this.speaking = true; utterance.onstart?.(); },
    cancel() { this.cancels++; this.speaking = false; },
    publishVoices(loaded) { this.voices = loaded; for (const fn of [...listeners]) fn(); },
  };
}

test("voice selection requires the requested language and prefers a regional match", () => {
  const voices = [
    { name: "English US", lang: "en-US" },
    { name: "English India", lang: "en-IN" },
    { name: "Marathi", lang: "mr-IN" },
    { name: "Hindi India", lang: "hi-IN" },
  ];
  assert.equal(selectVoice(voices, "mr-IN").name, "Marathi");
  assert.equal(selectVoice(voices, "en-IN").name, "English India");
  assert.equal(selectVoice(voices, "hi-IN").name, "Hindi India");
  assert.equal(selectVoice(voices, "mr-IN").lang, "mr-IN");
  assert.equal(selectVoice(voices, "fr-FR"), null);
  assert.equal(selectVoice([{ name: "English US", lang: "en-US" }], "en-IN").lang, "en-US");
});

test("voice waits for asynchronous browser voice loading and preserves the utterance", async () => {
  const synth = makeSynth([]);
  const statuses = [];
  const voice = createVoiceController({
    synth, Utterance: FakeUtterance,
    locale: { en: "en-IN", mr: "mr-IN", hi: "hi-IN" },
    status: code => statuses.push(code), voiceWaitMs: 250,
  });
  const pending = voice.speak("नमस्कार", "mr");
  setTimeout(() => synth.publishVoices([{ name: "Marathi", lang: "mr-IN" }]), 10);
  assert.equal(await pending, true);
  assert.equal(synth.spoken.length, 1);
  assert.equal(synth.spoken[0].lang, "mr-IN");
  assert.equal(synth.spoken[0].voice.name, "Marathi");
  assert.equal(synth.spoken[0].text, "नमस्कार");
  assert.ok(statuses.includes("speaking"));
  voice.stop();
  assert.equal(synth.cancels, 1);
  assert.equal(voice.speaking, false);
});

test("a new utterance cancels the previous one and an unavailable language is not substituted", async () => {
  const synth = makeSynth([{ name: "English", lang: "en-IN" }]);
  const statuses = [];
  const voice = createVoiceController({
    synth, Utterance: FakeUtterance,
    locale: { en: "en-IN", mr: "mr-IN", hi: "hi-IN" }, status: code => statuses.push(code),
  });
  assert.equal(await voice.speak("First", "en"), true);
  assert.equal(await voice.speak("Second", "en"), true);
  assert.equal(synth.cancels, 1);
  assert.equal(synth.spoken.length, 2);
  assert.equal(await voice.speak("मराठी", "mr"), false);
  assert.equal(synth.spoken.length, 2);
  assert.ok(statuses.includes("missing"));
});

test("English India falls back to an installed English voice and matches its locale", async () => {
  const synth = makeSynth([{ name: "English US", lang: "en-US" }]);
  const voice = createVoiceController({
    synth, Utterance: FakeUtterance,
    locale: { en: "en-IN", mr: "mr-IN", hi: "hi-IN" },
  });
  assert.equal(await voice.speak("Hello", "en"), true);
  assert.equal(synth.spoken[0].voice.lang, "en-US");
  assert.equal(synth.spoken[0].lang, "en-US");
});

test("a missing local Marathi voice uses the explicit Marathi provider fallback", async () => {
  const synth = makeSynth([{ name: "English", lang: "en-IN" }]);
  const fallbackLanguages = [];
  const voice = createVoiceController({
    synth, Utterance: FakeUtterance,
    locale: { en: "en-IN", mr: "mr-IN", hi: "hi-IN" },
    fallbackSpeak: async (text, language) => {
      fallbackLanguages.push(language);
      return { text, start: async () => {}, stop() {} };
    },
  });
  assert.equal(await voice.speak("नमस्कार", "mr"), true);
  assert.deepEqual(fallbackLanguages, ["mr"]);
  assert.equal(synth.spoken.length, 0);
  voice.stop();
  assert.equal(voice.speaking, false);
});

test("muting while Marathi cloud audio is pending prevents later playback", async () => {
  const synth = makeSynth([{ name: "Hindi", lang: "hi-IN" }]);
  const statuses = [];
  let finishFallback;
  let started = 0;
  let stopped = 0;
  const voice = createVoiceController({
    synth, Utterance: FakeUtterance,
    locale: { en: "en-IN", mr: "mr-IN", hi: "hi-IN" },
    status: code => statuses.push(code),
    fallbackSpeak: () => new Promise(resolve => { finishFallback = resolve; }),
  });
  const pending = voice.speak("नमस्कार", "mr");
  await new Promise(resolve => setImmediate(resolve));
  voice.stop();
  finishFallback({
    start: async () => { started++; },
    stop: () => { stopped++; },
  });
  assert.equal(await pending, false);
  assert.equal(started, 0);
  assert.equal(stopped, 1);
  assert.equal(voice.speaking, false);
  assert.equal(statuses.includes("failed"), false);
});

test("chat layout keeps messages, four actions, and input in separate responsive regions", () => {
  const css = fs.readFileSync(path.join(__dirname, "../css/v3.css"), "utf8");
  const chat = fs.readFileSync(path.join(__dirname, "../js/chat.js"), "utf8");
  assert.match(css, /#krishi-panel\s*\{[^}]*position:\s*fixed/s);
  assert.match(css, /\.krishi-messages\s*\{[^}]*overflow-y:\s*auto/s);
  assert.match(css, /\.krishi-chips\s*\{[^}]*grid-template-columns:\s*repeat\(2/s);
  assert.match(css, /\.krishi-input-row\s*\{[^}]*align-items:\s*center/s);
  assert.match(chat, /const actions=\[\["report".*\["prices"/s);
  assert.match(chat, /id="krishi-speak"[^>]*aria-pressed/);
  assert.match(chat, /button\.innerHTML=speakerOn\?/);
  assert.doesNotMatch(chat, /krishi-stop|stopVoiceButton|\?\?\?/);
  assert.doesNotMatch(chat, /id="krishi-stop"/);
  assert.doesNotMatch(css, /krishi-voice-toggle\.needs-enable\s*\{[^}]*width:\s*70px/s);
});
