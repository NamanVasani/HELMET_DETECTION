// Helmet service worker. Privacy rule: it caches ONLY the static app shell listed below.
// API answers, event images, exports and the live video stream are never intercepted or stored.
const CACHE = 'helmet-shell-v1';
const SHELL = ['/', '/static/app.js', '/static/app.css', '/static/icon.svg', '/static/icon-192.png',
  '/static/icon-512.png', '/static/icon-180.png', '/manifest.webmanifest'];

self.addEventListener('install', event => {
  event.waitUntil(caches.open(CACHE).then(cache => cache.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', event => {
  event.waitUntil(caches.keys()
    .then(keys => Promise.all(keys.filter(key => key !== CACHE).map(key => caches.delete(key))))
    .then(() => self.clients.claim()));
});

self.addEventListener('fetch', event => {
  const request = event.request;
  const url = new URL(request.url);
  // Anything that is not a plain GET for a shell file goes straight to the network, untouched.
  if (request.method !== 'GET' || url.origin !== self.location.origin || url.search || !SHELL.includes(url.pathname)) return;
  // Network first so updates show at once; the cached copy is only an offline fallback.
  event.respondWith(fetch(request).then(response => {
    if (response.ok) {
      const copy = response.clone();
      caches.open(CACHE).then(cache => cache.put(request, copy));
    }
    return response;
  }).catch(() => caches.match(request)));
});
