import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PAGES = ["index.html", "ai.html", "dashboard.html", "about.html", "contact.html", "team.html"]


class VisibleText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.values = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self.skip += 1
        for name, value in attrs:
            if name in {"alt", "placeholder", "title", "aria-label"} and value:
                self.values.append(" ".join(value.split()))

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"} and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        value = " ".join(data.split())
        if value and not self.skip:
            self.values.append(value)


def load_locale(code):
    return json.loads((ROOT / "locales" / f"{code}.json").read_text(encoding="utf-8"))["messages"]


@pytest.mark.parametrize("language", ["mr", "hi"])
def test_every_static_page_string_has_a_translation(language):
    messages = load_locale(language)
    missing = set()
    for page in PAGES:
        parser = VisibleText()
        source = (ROOT / page).read_text(encoding="utf-8")
        if page == "dashboard.html":
            source = re.sub(r'<div class="dash-block"><h2>.*?Local weather.*?</div></div>', "", source, flags=re.DOTALL)
        parser.feed(source)
        missing.update(value for value in parser.values if value not in messages)
    assert not missing, f"Missing {language} strings: {sorted(missing)}"


def test_dictionaries_have_english_fallback_for_all_localized_keys():
    english = load_locale("en")
    for language in ("mr", "hi"):
        localized = load_locale(language)
        assert not (set(localized) - set(english)), f"{language} keys absent from English fallback"
        assert all(isinstance(value, str) and value for value in localized.values())


def test_localized_values_have_no_encoding_replacement_damage():
    for language in ("mr", "hi"):
        messages = load_locale(language)
        damaged = [key for key, value in messages.items() if "???" in value or "\ufffd" in value]
        assert not damaged, f"Damaged {language} translations: {damaged}"


def test_all_application_pages_load_shared_i18n_before_widget():
    for page in PAGES:
        source = (ROOT / page).read_text(encoding="utf-8")
        assert 'js/i18n.js?v=i18n-4' in source, page
        assert "locales/" not in source, "locale JSON must remain centralized in the i18n runtime"
    runtime = (ROOT / "js/i18n.js").read_text(encoding="utf-8")
    assert "localStorage.setItem(STORAGE_KEY" in runtime
    assert "MutationObserver" in runtime
    assert "translateRemote" in runtime
    chat = (ROOT / "js/chat.js").read_text(encoding="utf-8")
    assert 'agrivision:languagechange' in chat


def test_dynamic_diagnosis_labels_and_weather_messages_are_localized():
    required = [
        "Late Blight", "Symptoms", "Causes", "Prevention", "Treatment", "Healthy",
        "INR {amount} / quintal ", "Disease detection is unsupported for {plant}. The disease model covers nine plants only.",
        "Translation unavailable in this language. Configure the translation service to view this report.",
        "No plant identifications are saved in this browser.",
        "Confidence distribution is unavailable until a genuine prediction is recorded.",
        "Drift reporting starts after a model is approved and activated.",
        "No genuine production predictions to summarize yet.",
    ]
    for language in ("mr", "hi"):
        messages = load_locale(language)
        assert {value for value in required if value not in messages} == set()

