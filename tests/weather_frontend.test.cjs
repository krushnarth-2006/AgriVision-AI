const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "..");
const source = fs.readFileSync(path.join(root, "js", "script.js"), "utf8");
const page = fs.readFileSync(path.join(root, "weather.html"), "utf8");

test("weather uses the original direct Open-Meteo seven-day request", () => {
  assert.ok(source.includes("https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}"));
  assert.ok(source.includes("current=temperature_2m,relative_humidity_2m,precipitation,weather_code"));
  assert.ok(source.includes("daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code"));
  assert.ok(source.includes("timezone=auto&forecast_days=7"));
  assert.equal(source.includes("/weather/forecast"), false);
});

test("original city selector and GPS callback drive weather requests", () => {
  assert.ok(page.includes('<select id="citySelect"></select>'));
  assert.ok(source.includes('const CITIES = { Pune: [18.52, 73.86]'));
  assert.ok(source.includes('navigator.geolocation.getCurrentPosition'));
  assert.ok(source.includes('fetchWeather(p.coords.latitude, p.coords.longitude, "Your location")'));
  assert.ok(source.includes('citySelect.addEventListener("change"'));
});

test("current values, seven-day forecast and crop risk render from the provider payload", () => {
  assert.ok(source.includes('d.current.temperature_2m'));
  assert.ok(source.includes('d.current.relative_humidity_2m'));
  assert.ok(source.includes('d.current.precipitation || 0'));
  assert.ok(source.includes('w.daily.time.map((t, i)'));
  assert.ok(source.includes('renderRisk(w)'));
  assert.ok(source.includes('scoreRisk(w.temp, w.humidity, w.rain'));
});

test("weather page uses the historical stylesheet and original cards", () => {
  assert.ok(page.includes('href="css/style.css"'));
  assert.equal(page.includes("css/agritech.css"), false);
  assert.ok(page.includes('id="temperature"'));
  assert.ok(page.includes('id="humidity"'));
  assert.ok(page.includes('id="rain"'));
  assert.ok(page.includes('id="forecast"'));
  assert.ok(page.includes('id="riskList"'));
});
