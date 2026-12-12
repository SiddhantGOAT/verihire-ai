import { Scanner } from "@/components/Scanner";

const STAGES = [
  ["Input", "Pasted text, a screenshot read by Tesseract OCR on the server, or a page scraped by the Chrome extension."],
  ["Preprocess", "The text is cleaned and links, email domains, phone numbers, pay figures and urgency phrases are pulled out."],
  ["Dual branch", "A language model scores the wording while gradient-boosted trees score 15 structural red flags."],
  ["Fuse + explain", "Risk = 100 × (0.65 · P_text + 0.35 · P_meta), then split into points per phrase and per check."],
  ["Verdict", "A gauge, highlighted phrases and a checklist, so you can see why and not just what."],
];

export default function Home() {
  return (
    <>
      <section className="pb-8 pt-4 sm:pb-10 sm:pt-8">
        <p className="eyebrow">Recruitment fraud forensics</p>
        <h1 className="mt-3 max-w-3xl font-display text-4xl font-semibold leading-[1.05] tracking-tight text-balance sm:text-6xl">Is this internship real?</h1>
        <p className="mt-4 max-w-2xl text-base leading-relaxed text-muted sm:text-lg">
          Paste a posting, drop a screenshot or scan a job page from your browser. You get a fraud risk score out of 100 and the exact phrases and red flags behind it.
        </p>
      </section>

      <Scanner />

      <section aria-labelledby="how" className="mt-16">
        <h2 id="how" className="font-display text-2xl font-semibold tracking-tight">
          What happens in a scan
        </h2>
        <ol className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          {STAGES.map(([name, body], i) => (
            <li key={name} className="glass p-4">
              <p className="font-mono text-xs text-uv">0{i + 1}</p>
              <h3 className="mt-1 font-medium">{name}</h3>
              <p className="mt-1.5 text-sm leading-relaxed text-muted">{body}</p>
            </li>
          ))}
        </ol>
        <p className="mt-6 max-w-2xl text-sm leading-relaxed text-muted">
          VeriHire is a screening aid, not proof. A low score does not guarantee a posting is genuine, and a high score is a reason to verify rather than a final judgement. No
          real employer asks you to pay to get hired.
        </p>
      </section>
    </>
  );
}
