/* RheoFlag Lab service worker: cache-first for same-origin assets and the
   pinned Pyodide CDN runtime, so repeat visits (and the solver) work offline. */
const CACHE = "rheoflag-lab-v2";

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(["./", "./index.html"])).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  const isPyodide = url.hostname === "cdn.jsdelivr.net" && url.pathname.includes("/pyodide/");
  if (e.request.method !== "GET" || !(url.origin === location.origin || isPyodide)) return;
  e.respondWith(
    caches.open(CACHE).then(async (cache) => {
      const hit = await cache.match(e.request, { ignoreSearch: e.request.mode === "navigate" });
      if (hit) return hit;
      try {
        const res = await fetch(e.request);
        if (res.ok || isPyodide) cache.put(e.request, res.clone());
        return res;
      } catch (err) {
        if (e.request.mode === "navigate") {
          const fallback = await cache.match("./index.html");
          if (fallback) return fallback;
        }
        throw err;
      }
    }),
  );
});
