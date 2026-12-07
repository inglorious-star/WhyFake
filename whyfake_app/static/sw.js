// WhyFake service worker (8 Dec 2026). It only lets browsers install WhyFake as an app, so that the
// phone's Share menu can send a news link and its headline to WhyFake. It caches nothing: every request
// goes to the network as usual.
self.addEventListener('install', e => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => { e.respondWith(fetch(e.request)); });
