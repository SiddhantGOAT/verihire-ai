const input = document.getElementById("api");
const statusEl = document.getElementById("status");

chrome.storage.local.get(["apiBase"]).then(({ apiBase }) => {
  input.value = apiBase || self.VERIHIRE_API_BASE;
});

document.getElementById("save").addEventListener("click", async () => {
  const value = input.value.trim().replace(/\/+$/, "");
  if (!/^https?:\/\/.+/.test(value)) {
    statusEl.textContent = "Enter a full address starting with http:// or https://";
    return;
  }
  await chrome.storage.local.set({ apiBase: value });
  const origin = new URL(value).origin + "/*";
  if (chrome.permissions?.request) {
    await chrome.permissions.request({ origins: [origin] });
  }
  statusEl.textContent = "Saved. New scans will use this address.";
});
