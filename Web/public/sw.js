/* RheoFlag showcase service worker: caches the two showcase pages and
   same-origin assets, plus the pinned Pyodide CDN runtime, so repeat visits
   (and custom browser runs) work offline. Navigations are network-first so a
   new deploy is picked up immediately, with cached pages as offline fallback. */
const CACHE = "rheoflag-showcase-v1";
const CORE = [
  "./",
  "./index.html",
  "./forward/",
  "./forward/index.html",
  "./inverse/",
  "./inverse/index.html",
];

const scopeUrl = (path) => new URL(path, self.location.href).href;
const FORWARD_ROOT = new URL("./forward/", self.location.href).pathname;
const INVERSE_ROOT = new URL("./inverse/", self.location.href).pathname;

self.addEventListener("install", (e) => {
  e.waitUntil(
    caches.open(CACHE)
      .then((cache) => Promise.all(CORE.map((url) => cache.add(url).catch(() => undefined))))
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

function navigationFallback(pathname) {
  if (pathname.startsWith(FORWARD_ROOT)) return scopeUrl("./forward/index.html");
  if (pathname.startsWith(INVERSE_ROOT)) return scopeUrl("./inverse/index.html");
  return scopeUrl("./index.html");
}

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  const isPyodide = url.hostname === "cdn.jsdelivr.net" && url.pathname.includes("/pyodide/");
  if (e.request.method !== "GET" || !(url.origin === location.origin || isPyodide)) return;

  if (e.request.mode === "navigate") {
    e.respondWith((async () => {
      const cache = await caches.open(CACHE);
      try {
        const res = await fetch(e.request);
        if (res.ok) cache.put(e.request, res.clone()).catch(() => undefined);
        return res;
      } catch (err) {
        const hit = await cache.match(e.request, { ignoreSearch: true });
        if (hit) return hit;
        const fallback = await cache.match(navigationFallback(url.pathname));
        if (fallback) return fallback;
        throw err;
      }
    })());
    return;
  }

  e.respondWith(
    caches.open(CACHE).then(async (cache) => {
      const hit = await cache.match(e.request);
      if (hit) return hit;
      try {
        const res = await fetch(e.request);
        if (res.ok || isPyodide) cache.put(e.request, res.clone()).catch(() => undefined);
        return res;
      } catch (err) {
        if (isPyodide) {
          const cached = await cache.match(e.request);
          if (cached) return cached;
        }
        throw err;
      }
    }),
  );
});
