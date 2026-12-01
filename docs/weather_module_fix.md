# Weather, GPS, crop risk and city autocomplete fix

Updated 30 November 2026.

## Findings and changes

| Area | Root cause | Change | Status |
|---|---|---|---|
| Weather API | The app already uses the backend `/weather/forecast` route and Open-Meteo without credentials. The response validator called `date.fromisoformat` without importing `date`, so a valid provider response could fail. | Import `date`; retain strict validation of current values and all seven daily arrays; validate client-side before rendering. | Implemented and verified through a temporary FastAPI instance against the real provider, plus mocked failure/invalid-payload regressions. The older instance occupying port 8000 returned 503 and should be restarted to load the updated code. |
| GPS | Reverse-geocoding and weather fetch shared one failure path. A reverse lookup error therefore discarded valid browser coordinates and incorrectly presented as a location failure. Permission-denied and other GPS errors were combined. | GPS now validates and commits the coordinates first, requests weather concurrently with optional reverse geocoding, shows coordinates if no locality is returned, and separates permission, unavailable-position and timeout messages. | Implemented and verified in headless Edge using the exact GPS coordinates and real backend weather/geocoding endpoints. The browser geolocation callback was supplied by a deterministic test override; the OS permission prompt was not exercised. |
| City picker | The shared `.weather-actions button` rule had greater specificity than `.location-option` and painted every suggestion dark green. | Scoped neutral white defaults and light-green keyboard/mouse selection styling; added scroll styling, layering, outside-click closing and mobile width handling. | Implemented and verified in headless Edge: computed default/selected colors, keyboard and pointer selection, Escape, no-results, outside click, and desktop/tablet/mobile positioning. |
| City lookup | Existing GeoNames-backed `/locations/search` returns Maharashtra places with coordinates. Weather is requested after suggestion selection; reverse lookup may improve the label but is not required. | Kept the local index and selection/keyboard flow; added coordinate and response validation. | Implemented and verified for all six requested cities against actual Open-Meteo requests. |
| Forecast | Backend validation requires seven daily values; frontend previously omitted dates and daily precipitation from each card. | Forecast cards now show localized weekday/date, high/low temperature, rain chance and precipitation amount. | Implemented and verified for seven real daily records. |
| Crop risk | Existing rule-based engine and rules were intact; they depend on weather values. | Preserved the existing engine and feed it validated live values. | Implemented. For the observed Pune sample (22.4 °C, 54% humidity, 0.0 mm current precipitation), all six configured rules scored Low. This remains an advisory, not a disease diagnosis. |
| Languages | Static dictionaries already cover the weather controls, risk labels and WMO conditions. The new GPS fallback states were missing. | Added Marathi and Hindi entries for reverse-geocoding fallback, unavailable position, timeout, selected-location headings and loading states. | Dictionary tests pass; browser changed to Marathi and Hindi and confirmed Devanagari headings and weather labels. |

## Regression comparison

The latest committed `js/script.js` in `HEAD` fetched Open-Meteo directly from the browser and used a fixed city list. The current workspace changed that path to the FastAPI `/weather/forecast` route, added the GeoNames suggestion API and reverse geocoding, and introduced a strict seven-day response check. The browser now relies on the backend route: if it returns a non-2xx response, `fetchWeather` reports “Weather service unavailable.” A request to the already-running backend on port 8000 returned HTTP 503, while a fresh temporary backend with outbound provider access returned HTTP 200. Separately, the client’s date regex had been double-escaped and would reject otherwise valid ISO forecast dates; this has been fixed. No API key is required for Open-Meteo.

The GPS inconsistency came from treating reverse geocoding and weather as one operation. Valid coordinates were discarded if reverse lookup failed. GPS coordinates are now committed as the selected location first, and the weather request begins independently while reverse geocoding improves only the displayed locality. GPS and manual selections share one persisted location state, and request IDs prevent an older weather or reverse-geocoding response from replacing a newer selection.

## Provider and terms

Current weather comes from the backend, which requests Open-Meteo's Forecast API. It needs no key for non-commercial use. Open-Meteo's free API terms restrict use to non-commercial applications and set request limits; commercial use requires a paid API plan. The page already credits Open-Meteo. Forecast data requires CC BY 4.0 attribution. See [Open-Meteo terms](https://open-meteo.com/en/terms), [licence](https://open-meteo.com/en/license) and [Forecast API documentation](https://open-meteo.com/en/docs).

GPS place labels use backend reverse geocoding with Nominatim. City suggestions use the checked-in GeoNames-derived Maharashtra index, so searching does not depend on a third-party geocoder.

## Live provider check

The real Open-Meteo endpoint returned current observations and seven forecast dates for each selected GeoNames coordinate through the temporary FastAPI instance. For screenshot coordinates `18.4650, 73.8665`, Nominatim returned city and district `Pune`, state `Maharashtra`, country `India`; the UI displays the deduplicated `Pune, Maharashtra, India`. Open-Meteo returned nearby model-grid point `(18.453426, 73.88454)`. At `2026-11-30T23:00`, current conditions were 21.0 °C, 59% relative humidity, and 0.0 mm precipitation. Daily minima were 17.8, 16.7, 14.9, 16.5, 18.7, 19.6 and 19.8 °C; maxima were 28.2, 27.6, 28.6, 29.9, 31.0, 31.1 and 31.4 °C. Daily precipitation totals were all 0.0 mm. In the browser pass at 23:15, Pune showed 21 °C, 60% humidity and 0.0 mm current precipitation. Weather naturally changes.

| Place | Latitude, longitude | Temperature | Relative humidity | Current precipitation | Forecast days |
|---|---:|---:|---:|---:|---:|
| Pune | 18.51957, 73.85535 | 21.8 °C | 57% | 0.0 mm | 7 |
| Mumbai | 19.07283, 72.88261 | 26.5 °C | 83% | 0.0 mm | 7 |
| Baramati | 18.20987, 74.45347 | 21.4 °C | 60% | 0.0 mm | 7 |
| Kolhapur | 16.69013, 74.22981 | 21.1 °C | 58% | 0.0 mm | 7 |
| Nashik | 19.98200, 73.76883 | 21.2 °C | 58% | 0.0 mm | 7 |
| Nagpur | 21.14631, 79.08491 | 20.0 °C | 51% | 0.0 mm | 7 |

The forecast test also verifies date parsing, seven-entry arrays, coordinates, missing fields, timeout and connection-failure behavior using mock responses. Mock test outputs are not live weather results.

## Verification

- Focused weather/location, localization and risk tests: **32 passed** after adding an exact-coordinate regression.
- Node tests: **11 passed**, including four weather frontend contract tests; syntax checks passed for app, chat and voice JavaScript.
- Full Python suite: **161 passed, 1 failed**. The failure is the existing `tests/test_dvc_plant_identifier.py::test_dvc_pipeline_keeps_legacy_disease_and_plant_validation_stages`, which expects obsolete DVC `evaluate` and `retrain` stages. Those stages were intentionally removed earlier according to `docs/10_hour_completion_plan.md`; this weather task did not change DVC.
- Temporary FastAPI instances on ports 8002 and 8004 returned HTTP 200 from `/weather/forecast`; all six city searches resolved and returned seven daily values each. The older instance occupying port 8000 returned HTTP 503; restart that instance to load the updated code and ensure it can reach Open-Meteo.
- Real browser smoke: GPS callback supplied the exact screenshot coordinates and used live reverse geocoding plus live weather; reverse-geocoding failure was then simulated while the live weather request succeeded. Manual Mumbai (keyboard) and Nashik (pointer) selection returned live forecasts. All six required place searches resolved exact GeoNames entries and real seven-day forecasts. Desktop, tablet and mobile dropdown bounds, computed colors, Escape, no-results and outside-click close passed with no browser exceptions. The OS-level GPS permission prompt and physical-device GPS remain untested.

To repeat the browser smoke, start the backend with CORS for the local static origin and start the static server on port 8766. Launch Edge with `--headless=new --remote-debugging-port=9445 --user-data-dir=<temporary-profile> about:blank`, then run:

```powershell
$env:AGRIVISION_CDP_PORT = '9445'
$env:AGRIVISION_FRONTEND_URL = 'http://127.0.0.1:8766/weather.html'
$env:AGRIVISION_API_URL = 'http://127.0.0.1:8004'
node scripts/weather_browser_smoke.cjs
```

## Files changed

- `backend/localization.py`
- `js/script.js`
- `css/agritech.css`
- `locales/en.json`, `locales/mr.json`, `locales/hi.json`
- `tests/test_localization_locations.py`, `tests/test_i18n.py`
- `tests/weather_frontend.test.cjs`
- `scripts/weather_browser_smoke.cjs`
- `ai.html`, `dashboard.html`, `weather.html`, `sw.js` (cache-busting updated weather frontend)
- `docs/weather_module_fix.md`


