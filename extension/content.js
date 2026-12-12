// Injects a floating "Verify with AI" button, scrapes the active listing and shows the
// risk score in an overlay. All text is inserted with textContent (never innerHTML).
(() => {
  if (window.__verihireLoaded) return;
  window.__verihireLoaded = true;

  // Best-effort selectors for the job description container on each site. These sites
  // change their markup often; if none match, the script falls back to the page's main content.
  const SELECTORS = {
    "www.linkedin.com": ["#job-details", ".jobs-description__content", ".jobs-box__html-content", ".show-more-less-html__markup", ".description__text"],
    "internshala.com": ["#details_container", ".internship_details", ".detail_view", ".individual_internship"],
    "unstop.com": [".un_editor_text_live", "app-competition-detail", ".opportunity-detail", ".about_game"],
  };
  const BANDS = { low: "Low risk", caution: "Caution", high: "High fraud risk" };

  function scrape() {
    const selected = String(window.getSelection() || "").trim();
    if (selected.length > 120) return selected; // highlighted text always wins
    for (const q of SELECTORS[location.hostname] || []) {
      const el = document.querySelector(q);
      const text = el && el.innerText ? el.innerText.trim() : "";
      if (text.length > 200) return document.title + "\n" + text;
    }
    const main = document.querySelector("main") || document.body;
    return (main.innerText || "").trim();
  }

  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  };

  const button = el("button", "vh-btn", "Verify with AI");
  button.type = "button";
  const panel = el("div", "vh-panel");
  panel.hidden = true;
  panel.setAttribute("role", "dialog");
  panel.setAttribute("aria-label", "VeriHire AI result");
  document.body.append(button, panel);

  function show(children) {
    panel.replaceChildren();
    const close = el("button", "vh-close", "×");
    close.type = "button";
    close.setAttribute("aria-label", "Close");
    close.addEventListener("click", () => (panel.hidden = true));
    panel.append(close, ...children);
    panel.hidden = false;
  }

  function render(r) {
    const head = el("div", "vh-head vh-" + r.band);
    head.append(el("div", "vh-score", String(Math.round(r.score))), el("div", "vh-band", BANDS[r.band] + " · risk score out of 100"));
    const nodes = [head];
    const flags = r.rules.filter((x) => x.pts >= 1).slice(0, 4);
    if (flags.length) {
      nodes.push(el("div", "vh-label", "Why it was flagged"));
      const list = el("ul", "vh-list");
      flags.forEach((x) => list.append(el("li", "", x.label + "  (+" + x.pts.toFixed(1) + ")")));
      nodes.push(list);
    }
    const phrases = r.riskPhrases.filter((p) => p.pts >= 1).slice(0, 5);
    if (phrases.length) {
      nodes.push(el("div", "vh-label", "Suspicious phrases"));
      const wrap = el("div", "vh-chips");
      phrases.forEach((p) => wrap.append(el("span", "vh-chip", p.phrase)));
      nodes.push(wrap);
    }
    if (!flags.length && !phrases.length) nodes.push(el("p", "vh-note", "No strong red flags were found in this listing."));
    nodes.push(el("p", "vh-note", "Tip: select the posting text first to scan exactly that selection."));
    show(nodes);
  }

  button.addEventListener("click", () => {
    const text = scrape().slice(0, 20000);
    if (text.length < 40) return show([el("p", "vh-error", "No job posting text was found on this page. Select the posting text and click again.")]);
    button.disabled = true;
    button.textContent = "Scanning…";
    chrome.runtime.sendMessage({ type: "VERIHIRE_SCAN", text, url: location.href }, (res) => {
      button.disabled = false;
      button.textContent = "Verify with AI";
      if (chrome.runtime.lastError || !res) return show([el("p", "vh-error", "The extension could not start the scan. Reload the page and try again.")]);
      if (!res.ok) return show([el("p", "vh-error", res.error)]);
      render(res.result);
    });
  });
})();
