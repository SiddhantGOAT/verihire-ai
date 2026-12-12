// Service worker: the content script hands over the scraped text and this worker calls
// the VeriHire API (the API sends CORS headers, so no extra host permission is needed).
importScripts("config.js");

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || msg.type !== "VERIHIRE_SCAN") return undefined;
  (async () => {
    try {
      const stored = await chrome.storage.local.get(["apiBase", "clientId"]);
      const apiBase = (stored.apiBase || self.VERIHIRE_API_BASE).replace(/\/+$/, "");
      let clientId = stored.clientId;
      if (!clientId) {
        clientId = "ext_" + crypto.randomUUID().replace(/-/g, "");
        await chrome.storage.local.set({ clientId });
      }
      const res = await fetch(apiBase + "/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: msg.text, source: "extension", sourceUrl: msg.url, clientId }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) sendResponse({ ok: true, result: data.result });
      else sendResponse({ ok: false, error: data.error || "The VeriHire server returned an error (" + res.status + ")." });
    } catch (err) {
      sendResponse({ ok: false, error: "Could not reach the VeriHire server. Click the extension icon to check the server address." });
    }
  })();
  return true; // keep the message channel open for the async reply
});
