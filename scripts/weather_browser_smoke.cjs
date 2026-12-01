// Real browser verification of the historical direct Open-Meteo weather path.
// The fixed geolocation callback supplies reproducible coordinates; all weather
// responses are fetched live from Open-Meteo by the browser.
const assert = require("node:assert/strict");

const cdpPort = process.env.AGRIVISION_CDP_PORT || "9455";
const frontendUrl = process.env.AGRIVISION_FRONTEND_URL || "http://127.0.0.1:5501/weather.html";
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));

async function main() {
  const targetResponse = await fetch(`http://127.0.0.1:${cdpPort}/json/new?about:blank`, { method: "PUT" });
  if (!targetResponse.ok) throw new Error(`Could not open browser page: HTTP ${targetResponse.status}`);
  const target = await targetResponse.json();
  const socket = new WebSocket(target.webSocketDebuggerUrl);
  const pending = new Map(), requests = [], failures = [];
  let nextId = 0;
  const command = (method, params = {}) => new Promise((resolve, reject) => {
    const id = ++nextId;
    pending.set(id, message => message.error ? reject(new Error(message.error.message)) : resolve(message.result));
    socket.send(JSON.stringify({ id, method, params }));
  });
  socket.addEventListener("message", event => {
    const message = JSON.parse(event.data);
    if (message.id && pending.has(message.id)) { pending.get(message.id)(message); pending.delete(message.id); }
    if (message.method === "Network.responseReceived" && message.params.response.url.includes("api.open-meteo.com/v1/forecast")) {
      requests.push({ url: message.params.response.url, status: message.params.response.status });
    }
    if (message.method === "Network.loadingFailed" && message.params.type === "Fetch") failures.push(message.params.errorText);
  });
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", reject, { once: true });
  });
  const evaluate = async expression => {
    const response = await command("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    if (response.exceptionDetails) throw new Error(response.exceptionDetails.text);
    return response.result.value;
  };
  const waitFor = async (expression, timeoutMs = 35000) => {
    const started = Date.now();
    while (Date.now() - started < timeoutMs) {
      if (await evaluate(expression)) return;
      await pause(250);
    }
    throw new Error(`Timed out. Browser status: ${await evaluate('document.getElementById("weatherStatus")?.textContent')}`);
  };

  try {
    await command("Page.enable");
    await command("Runtime.enable");
    await command("Network.enable");
    await command("Page.addScriptToEvaluateOnNewDocument", { source: `
      Object.defineProperty(navigator, "geolocation", { configurable: true, value: {
        getCurrentPosition(success) { success({ coords: { latitude: 18.4650, longitude: 73.8665 } }); }
      }});
    ` });
    await command("Page.navigate", { url: frontendUrl });
    await waitFor('document.readyState === "complete" && !!document.getElementById("weatherButton")');
    await evaluate('localStorage.removeItem("agrivision.weather.v1"); document.getElementById("weatherButton").click()');
    await waitFor('!!JSON.parse(localStorage.getItem("agrivision.weather.v1") || "null") && document.querySelectorAll(".fc-day").length === 7');
    const gps = await evaluate(`({ status: document.getElementById("weatherStatus").textContent, temperature: document.getElementById("temperature").textContent, humidity: document.getElementById("humidity").textContent, precipitation: document.getElementById("rain").textContent, forecastDays: document.querySelectorAll(".fc-day").length, riskRows: document.querySelectorAll("#riskList .risk-item").length, saved: JSON.parse(localStorage.getItem("agrivision.weather.v1")) })`);
    assert.match(gps.temperature, /\d+°C/);
    assert.match(gps.humidity, /\d+%/);
    assert.match(gps.precipitation, /\d+\.\d mm/);
    assert.equal(gps.forecastDays, 7);
    assert.ok(gps.riskRows > 0);
    assert.equal(gps.saved.label, "Your location");
    assert.ok(requests.some(item => item.status === 200 && item.url.includes("latitude=18.465") && item.url.includes("longitude=73.8665")), JSON.stringify(requests));

    await evaluate(`(() => { const select = document.getElementById("citySelect"); select.value = "Pune"; select.dispatchEvent(new Event("change", { bubbles: true })); })()`);
    await waitFor('JSON.parse(localStorage.getItem("agrivision.weather.v1") || "null")?.label === "Pune" && document.querySelectorAll(".fc-day").length === 7');
    const manual = await evaluate(`({ status: document.getElementById("weatherStatus").textContent, temperature: document.getElementById("temperature").textContent, humidity: document.getElementById("humidity").textContent, precipitation: document.getElementById("rain").textContent, forecastDays: document.querySelectorAll(".fc-day").length, riskRows: document.querySelectorAll("#riskList .risk-item").length })`);
    assert.ok(requests.some(item => item.status === 200 && item.url.includes("latitude=18.52") && item.url.includes("longitude=73.86")), JSON.stringify(requests));
    assert.equal(manual.forecastDays, 7);
    assert.ok(manual.riskRows > 0);
    assert.deepEqual(failures, []);
    console.log(JSON.stringify({ gps, manual, liveOpenMeteoRequests: requests }, null, 2));
  } finally { socket.close(); }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
