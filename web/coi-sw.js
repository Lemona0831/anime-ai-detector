/* 이 페이지를 cross-origin isolated로 만들어 ONNX Runtime Web이 여러 스레드를 쓰게 하는 서비스 워커.
   응답마다 COOP/COEP(credentialless) 헤더를 붙임. (coi-serviceworker와 같은 방식, 직접 작성) */
self.addEventListener('install', function () { self.skipWaiting(); });
self.addEventListener('activate', function (e) { e.waitUntil(self.clients.claim()); });
self.addEventListener('fetch', function (e) {
  var req = e.request;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  if (new URL(req.url).origin !== self.location.origin) return;   // 다른 곳(CDN, 모델)은 그대로
  e.respondWith(fetch(req).then(function (res) {
    if (res.status === 0) return res;
    var h = new Headers(res.headers);
    h.set('Cross-Origin-Embedder-Policy', 'credentialless');
    h.set('Cross-Origin-Opener-Policy', 'same-origin');
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
  }).catch(function () { return fetch(req); }));
});
