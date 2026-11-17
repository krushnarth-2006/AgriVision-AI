/* AgriVision AI service worker - offline app shell (cache-first, stale-while-revalidate). */
const CACHE = "agrivision-v3";
const SHELL = [
  "./", "./index.html", "./ai.html", "./dashboard.html", "./weather.html",
  "./about.html", "./team.html", "./contact.html",
  "./css/style.css", "./css/v3.css",
  "./js/script.js", "./js/chat.js",
  "./data/market.json", "./data/risk_rules.json",
  "./data/icon.svg", "./data/icon-192.png", "./data/icon-512.png",
  "./manifest.webmanifest"
];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then(c => Promise.all(SHELL.map(u => c.add(u).catch(() => {})))).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return; // cross-origin (API, weather) -> network only
  e.respondWith(
    caches.match(req).then((cached) => {
      const network = fetch(req).then((res) => {
        if (res && res.status === 200 && res.type === "basic") {
          caches.open(CACHE).then(c => c.put(req, res.clone()));
        }
        return res;
      }).catch(() => cached);
      return cached || network;
    })
  );
});
