import type { Band } from "@/lib/verihire/model";

export const BAND_META: Record<Band, { label: string; color: string; text: string; advice: string }> = {
  low: {
    label: "Low risk",
    color: "#3ddc97",
    text: "text-safe",
    advice: "No strong fraud signals found. Still confirm the recruiter through the company's official website before sharing documents.",
  },
  caution: {
    label: "Caution",
    color: "#ffb547",
    text: "text-warn",
    advice: "Some warning signs. Verify the company independently and do not pay anything until you have.",
  },
  high: {
    label: "High fraud risk",
    color: "#ff6b6b",
    text: "text-risk",
    advice: "Strong signs of a scam. Do not pay any fee or share ID, bank or OTP details.",
  },
};

/** Semi-circular 0–100 gauge. The track shows the three bands; the bright arc is the score. */
export function RiskGauge({ score, band }: { score: number; band: Band }) {
  const meta = BAND_META[band];
  const arc = "M 20 112 A 90 90 0 0 1 200 112";
  const value = Math.max(0.01, Math.min(100, score));
  return (
    <div className="relative mx-auto w-full max-w-[280px]" role="img" aria-label={`Risk score ${Math.round(score)} out of 100: ${meta.label}`}>
      <svg viewBox="0 0 220 128" className="block w-full" aria-hidden="true">
        <g fill="none" strokeWidth="14">
          <path d={arc} pathLength={100} stroke="#3ddc97" strokeOpacity="0.2" strokeDasharray="29.4 100" />
          <path d={arc} pathLength={100} stroke="#ffb547" strokeOpacity="0.2" strokeDasharray="38.8 100" strokeDashoffset="-30.6" />
          <path d={arc} pathLength={100} stroke="#ff6b6b" strokeOpacity="0.2" strokeDasharray="29.6 100" strokeDashoffset="-70.4" />
          <path
            d={arc}
            pathLength={100}
            stroke={meta.color}
            strokeLinecap="round"
            strokeDasharray={`${value} 100`}
            className="gauge-value"
            style={{ filter: `drop-shadow(0 0 10px ${meta.color}66)` }}
          />
        </g>
        <g className="fill-muted font-mono" fontSize="9">
          <text x="20" y="126" textAnchor="middle">0</text>
          <text x="200" y="126" textAnchor="middle">100</text>
        </g>
      </svg>
      <div className="absolute inset-x-0 bottom-[10%] flex flex-col items-center">
        <span className={`font-mono text-6xl font-semibold leading-none tracking-tighter ${meta.text}`}>{Math.round(score)}</span>
      </div>
    </div>
  );
}
