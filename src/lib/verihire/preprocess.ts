// Stage 2 — preprocessing: clean the text, pull out structured signals, tokenize for
// Branch A and compute the 15 forensic features for Branch B.
// This file is shared verbatim by the training script and the live API, so training and
// inference can never drift apart.

export const FEATURE_KEYS = [
  "free_email",
  "messaging_contact",
  "short_url",
  "no_company_site",
  "upfront_fee",
  "unrealistic_pay",
  "urgency_count",
  "caps_ratio",
  "exclaim_density",
  "length_words",
  "has_company_profile",
  "interview_mention",
  "sensitive_data",
  "guarantee_claims",
  "role_detail",
] as const;

export type FeatureKey = (typeof FEATURE_KEYS)[number];

export interface Tok {
  /** normalised token fed to the text model */
  t: string;
  /** start / end character offsets in the cleaned text */
  s: number;
  e: number;
}

export interface FeatureHit {
  value: number;
  evidence: string[];
}

export interface Signals {
  urls: string[];
  emails: string[];
  emailDomains: string[];
  phones: string[];
  salaries: string[];
  urgency: string[];
  messaging: string[];
}

export interface Preprocessed {
  text: string;
  tokens: Tok[];
  truncated: boolean;
  wordCount: number;
  signals: Signals;
  features: Record<FeatureKey, FeatureHit>;
  vector: number[];
}

export const MAX_CHARS = 20000;
/** Branch A reads at most this many tokens (the n-gram analogue of a transformer's max length). */
export const MAX_TOKENS = 768;

const FREE_MAIL = new Set([
  "gmail.com", "yahoo.com", "yahoo.in", "yahoo.co.in", "outlook.com", "hotmail.com", "live.com",
  "rediffmail.com", "protonmail.com", "proton.me", "icloud.com", "aol.com", "ymail.com",
  "zohomail.in", "mail.com", "gmx.com", "yandex.com",
]);
const SHORTENERS = new Set([
  "bit.ly", "tinyurl.com", "cutt.ly", "rb.gy", "t.co", "goo.gl", "is.gd", "shorturl.at", "tiny.cc",
  "ow.ly", "rebrand.ly", "forms.gle", "linktr.ee", "t.ly", "shorter.me", "bl.ink",
]);
const MESSAGING_HOSTS = new Set(["wa.me", "t.me", "chat.whatsapp.com", "api.whatsapp.com", "telegram.me", "telegram.org", "whatsapp.com"]);
const NOT_A_SITE = new Set(["asp.net", "vb.net", "ado.net", "docs.google.com", "drive.google.com", "google.com", "youtube.com", "youtu.be", "instagram.com", "facebook.com"]);

const TLD = "(?:com|in|org|net|io|me|ly|gl|co|xyz|info|biz|online|site|app|link|shop|top|club|live|edu|gov|ai|dev|cc|gy|gd|at|ee)";
const URL_SRC = `(?:https?:\\/\\/|www\\.)[^\\s<>()"'\\]]+|\\b(?:t|wa)\\.(?:me|co)\\/[^\\s<>()"'\\]]+|\\b(?:[a-z0-9-]{2,}\\.)+${TLD}\\b(?:\\/[^\\s<>()"'\\]]*)?`;
const EMAIL_SRC = "[a-z0-9._%+-]+@[a-z0-9-]+(?:\\.[a-z0-9-]+)*\\.[a-z]{2,}";
const PLACEHOLDER_SRC = "#(?:URL|EMAIL|PHONE)_[0-9a-f]+#";

const TOKEN_RE = new RegExp(
  `${PLACEHOLDER_SRC}|${EMAIL_SRC}|${URL_SRC}|[₹$£€]|\\d[\\d,]*(?:\\.\\d+)?|[a-z]+(?:'[a-z]+)?|!+`,
  "gi",
);
const EMAIL_RE = new RegExp(EMAIL_SRC, "gi");
const URL_RE = new RegExp(URL_SRC, "gi");
const PHONE_RE = /(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}\b|\+\d{1,3}[\s-]?\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{3,4}\b/g;
const SALARY_RE =
  /(?:₹|\brs\.?|\binr\b|\$|\busd\b|£|€)\s?\d[\d,]*(?:\.\d+)?\s?(?:k\b|lpa\b|lakhs?\b|lacs?\b|crores?\b)?(?:\s?(?:-|–|to)\s?(?:₹|rs\.?|inr|\$)?\s?\d[\d,]*\s?(?:k\b|lpa\b|lakhs?\b)?)?(?:\s?(?:\/|per|a)\s?-?(?:day|week|month|hour|hr|annum|year|task)\b)?|\b\d[\d,.]*\s?(?:lpa|lakhs?|lacs?)\b(?:\s?(?:\/|per)\s?(?:month|year|annum))?/gi;

const URGENCY = [
  "limited seats", "limited slots", "limited openings", "limited vacancies", "limited time", "hurry", "urgent",
  "urgently", "immediately", "immediate joining", "apply now", "apply fast", "apply today", "join now", "join today",
  "register now", "register today", "only few seats", "few seats left", "seats filling fast", "today only", "act now",
  "act fast", "don't miss", "dont miss", "last chance", "offer ends", "within 24 hours", "within 2 hours",
  "first come first serve", "asap", "last date today", "closing soon", "spot offer", "book your seat", "slots left",
];
const URGENCY_RE = new RegExp(`\\b(?:${URGENCY.map((u) => u.replace(/ /g, "\\s+")).join("|")})\\b`, "gi");

const MESSAGING_RE = /\bwhats\s?app\b|\btelegram\b|\bwa\.me\/\S+|\bt\.me\/\S+|chat\.whatsapp\.com\/\S+/gi;
const NEGATION_RE = /\b(?:no|not|never|without|zero|don't|dont|do not|does not|doesn't|won't|will not|free of|nil)\b[^.!?\n]{0,28}$/i;

const FEE_RES: RegExp[] = [
  /\b(?:registration|training|security|processing|joining|enrol?lment|onboarding|verification|application|documentation|membership|activation|course|certification|certificate|laptop|kit|id[- ]card|uniform|caution|placement)\s+(?:fees?|charges?|deposit|amount|payment|money)\b/gi,
  /\brefundable\b/gi,
  /\b(?:pay|deposit|transfer|send|remit)\b[^.\n]{0,24}(?:₹|\brs\.?|\binr\b)\s?\d[\d,]*/gi,
  /\b(?:fees?|deposit|charges?|payment)\s+of\s+(?:only\s+|just\s+)?(?:₹|rs\.?|inr|\$)\s?\d[\d,]*/gi,
  /\bone[- ]time\s+(?:payment|fee|charge|investment)\b/gi,
  /\b(?:small|minimal|nominal|initial)\s+(?:investment|fee|deposit|payment|amount)\b/gi,
  /\b(?:wire transfer|money order|western union|gift cards?|recharge your account|prepaid task|top[- ]?up)\b/gi,
];
const EASY_MONEY_RE =
  /\b(?:earn|earning|earnings|make|income|get paid|paid|payout|profit|commission)\b[^\n]{0,60}\b(?:daily|per day|\/\s?day|a day|every day|per hour|\/\s?hr|hourly|weekly|per week|a week|per task|per review|per like|per video|per form|per page)\b/gi;
const NO_EXP_RE =
  /\b(?:no (?:prior |previous |work )?experience|no skills?|no qualification|no degree|no interview|no resume|anyone can (?:apply|join|do|earn)|without (?:any )?(?:experience|interview|investment|skills?)|no (?:special )?knowledge)\b/gi;
const LOW_EFFORT_RE =
  /\b(?:just|only)\s+(?:\d+|one|two|few|a few)(?:\s?(?:-|to)\s?\d+)?\s?(?:hours?|hrs?|minutes?|mins?)\b|\b(?:\d+|one|two)(?:\s?(?:-|to)\s?\d+)?\s?(?:hours?|hrs?)\s+(?:a|per|daily|every)\s?(?:day)?\b|\b(?:from (?:your )?(?:mobile|phone|home)|using (?:your )?(?:mobile|phone|smartphone)|copy[- ]paste|simple typing|like(?:ing)? (?:and|&) (?:subscrib|shar|comment)\w*|liking (?:videos|posts)|rate (?:hotels|products|apps)|simple tasks?|easy tasks?|be your own boss|work from anywhere)\b/gi;
const PROFILE_RE =
  /\b(?:about (?:us|the company|the organi[sz]ation|the team|the startup|the firm)|company profile|company overview|who we are|founded in|headquartered|our mission|our clients|our team|we are an? [^.\n]{0,60}(?:company|startup|firm|agency|organi[sz]ation|platform|studio|ngo|institute|consultancy)|is an? [^.\n]{0,60}(?:company|startup|firm|agency|organi[sz]ation|platform|studio|ngo)\b)/i;
const INTERVIEW_RE =
  /\b(?:interviews?|selection process|shortlist(?:ed|ing)?|assessment|aptitude test|technical round|hr round|screening|resume|cv|cover letter|portfolio|assignment round|written test)\b/gi;
const SENSITIVE_RE =
  /\b(?:aadha?ar|pan card|pan number|bank (?:account|details|passbook|statement)|account number|ifsc|otp|upi (?:id|pin)|cvv|debit card|credit card|atm card|passport copy|ssn|social security|net ?banking|paytm number|gpay number|phonepe number)\b/gi;
const GUARANTEE_RE =
  /\b(?:guarantee[ds]?|100\s?%|assured|sure[- ]shot|confirmed (?:job|placement|selection|offer)|direct (?:joining|selection|recruitment|offer)|no rejection|instant (?:offer|joining|payment|withdrawal|payout|approval)|genuine (?:work|job|company)|trusted (?:company|platform)|govt\.? (?:registered|approved)|risk[- ]free)\b/gi;
const ROLE_TERMS = [
  "responsibilities", "requirements", "qualifications", "skills", "experience", "degree", "bachelor", "proficiency",
  "knowledge of", "duties", "eligibility", "who can apply", "perks", "duration", "deadline", "reporting to",
  "day-to-day", "collaborate", "team", "role", "deliverables", "mentor", "stakeholders", "years", "benefits",
  "preferred", "familiarity", "ability to", "communication skills", "learning",
];
const ROLE_RE = new RegExp(`\\b(?:${ROLE_TERMS.join("|")})\\b`, "gi");

export function cleanText(raw: string): string {
  return raw
    .normalize("NFKC")
    .replace(/\r\n?/g, "\n")
    .replace(/[\u200B-\u200D\uFEFF\u00AD]/g, "")
    .replace(/[\u00A0\t]+/g, " ")
    .replace(/ +\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim()
    .slice(0, MAX_CHARS);
}

function stripTrail(u: string): string {
  return u.replace(/[.,;:!?)*_~]+$/, "");
}

export function hostOf(url: string): string {
  return url
    .toLowerCase()
    .replace(/^https?:\/\//, "")
    .replace(/^www\./, "")
    .split(/[/?#]/)[0];
}

function uniq(list: string[], cap = 12): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of list) {
    const k = item.toLowerCase();
    if (!seen.has(k)) {
      seen.add(k);
      out.push(item);
    }
    if (out.length >= cap) break;
  }
  return out;
}

function matches(text: string, re: RegExp, skipNegated = false): string[] {
  const out: string[] = [];
  re.lastIndex = 0;
  for (const m of text.matchAll(re)) {
    if (skipNegated && NEGATION_RE.test(text.slice(Math.max(0, m.index - 40), m.index))) continue;
    out.push(m[0].replace(/\s+/g, " ").trim());
  }
  return out;
}

function classify(raw: string): string {
  const c = raw[0];
  if (c === "#") return raw[1] === "U" || raw[1] === "u" ? "#url" : raw[1] === "E" || raw[1] === "e" ? "#email" : "#phone";
  if (c === "!") return "!";
  // Rupee amounts get their own token: in EMSCAD a "$" figure in the body leans fraudulent,
  // but nearly every Indian internship (real or fake) states a stipend.
  if (c === "₹") return "#inr";
  if (c === "$" || c === "£" || c === "€") return "#cur";
  if (c >= "0" && c <= "9") return raw.replace(/\D/g, "").length >= 10 ? "#phone" : "#num";
  if (raw.includes("@")) return "#email";
  if (raw.includes(".") || raw.includes("/")) {
    const host = hostOf(stripTrail(raw));
    if (MESSAGING_HOSTS.has(host)) return "#chatlink";
    if (SHORTENERS.has(host)) return "#shorturl";
    return "#url";
  }
  const w = raw.toLowerCase();
  return w === "rs" || w === "inr" ? "#inr" : w;
}

export function tokenize(text: string): { tokens: Tok[]; truncated: boolean } {
  const tokens: Tok[] = [];
  let truncated = false;
  TOKEN_RE.lastIndex = 0;
  for (const m of text.matchAll(TOKEN_RE)) {
    if (tokens.length >= MAX_TOKENS) {
      truncated = true;
      break;
    }
    tokens.push({ t: classify(m[0]), s: m.index, e: m.index + m[0].length });
  }
  return { tokens, truncated };
}

export function preprocess(raw: string): Preprocessed {
  const text = cleanText(raw);
  const { tokens, truncated } = tokenize(text);

  // ---- structured signals -------------------------------------------------
  const emails = uniq(matches(text, EMAIL_RE));
  const emailDomains = uniq(emails.map((e) => e.split("@")[1].toLowerCase()));
  const masked = text.replace(EMAIL_RE, (m) => " ".repeat(m.length));
  const urls = uniq(matches(masked, URL_RE).map(stripTrail).filter((u) => !NOT_A_SITE.has(hostOf(u)) || u.includes("/")));
  const phones = uniq(matches(text, PHONE_RE));
  const salaries = uniq(matches(text, SALARY_RE));
  const urgency = matches(text, URGENCY_RE);
  const messaging = matches(text, MESSAGING_RE);
  const placeholders = (text.match(/#URL_[0-9a-f]+#/g) ?? []).length;

  const hosts = urls.map(hostOf);
  const shortUrls = urls.filter((_, i) => SHORTENERS.has(hosts[i]));
  const companyHosts = hosts.filter((h) => !SHORTENERS.has(h) && !MESSAGING_HOSTS.has(h) && !NOT_A_SITE.has(h));
  const freeMails = emails.filter((e) => FREE_MAIL.has(e.split("@")[1].toLowerCase()));
  const corporateMails = emailDomains.filter((d) => !FREE_MAIL.has(d));

  const words = text.match(/[A-Za-z][A-Za-z']*/g) ?? [];
  const wordCount = words.length;
  const capsWords = words.filter((w) => w.length >= 3 && w === w.toUpperCase());
  const exclaims = (text.match(/!/g) ?? []).length;

  const fee = FEE_RES.flatMap((re) => matches(text, re, true));
  const easy = matches(text, EASY_MONEY_RE);
  const noExp = matches(text, NO_EXP_RE);
  const lowEffort = matches(text, LOW_EFFORT_RE);
  const interviewHits = matches(text, INTERVIEW_RE, true);
  const sensitive = matches(text, SENSITIVE_RE, true);
  const guarantee = matches(text, GUARANTEE_RE, true);
  const roleTerms = uniq(matches(text, ROLE_RE).map((r) => r.toLowerCase()), 40);
  const profile = text.match(PROFILE_RE);

  const payEvidence = [...easy, ...(salaries.length || easy.length ? noExp : []), ...(easy.length || noExp.length ? lowEffort : [])];
  const payScore =
    (easy.length ? 1 : 0) + (noExp.length && (salaries.length || easy.length) ? 1 : 0) + (lowEffort.length && (easy.length || noExp.length) ? 1 : 0);

  const features: Record<FeatureKey, FeatureHit> = {
    free_email: { value: freeMails.length ? 1 : 0, evidence: uniq(freeMails, 3) },
    messaging_contact: { value: Math.min(messaging.length, 3), evidence: uniq(messaging, 3) },
    short_url: { value: Math.min(shortUrls.length, 2), evidence: uniq(shortUrls, 3) },
    no_company_site: {
      value: companyHosts.length || corporateMails.length || placeholders ? 0 : 1,
      evidence: uniq([...companyHosts, ...corporateMails], 3),
    },
    upfront_fee: { value: Math.min(fee.length, 4), evidence: uniq(fee, 4) },
    unrealistic_pay: { value: payScore, evidence: uniq(payEvidence, 4) },
    urgency_count: { value: Math.min(urgency.length, 6), evidence: uniq(urgency, 4) },
    caps_ratio: { value: wordCount ? Math.round((capsWords.length / wordCount) * 1000) / 1000 : 0, evidence: uniq(capsWords, 4) },
    exclaim_density: { value: wordCount ? Math.min(20, Math.round((exclaims / wordCount) * 1000) / 10) : 0, evidence: [] },
    length_words: { value: wordCount, evidence: [] },
    has_company_profile: { value: profile ? 1 : 0, evidence: profile ? [profile[0].slice(0, 60)] : [] },
    interview_mention: { value: interviewHits.length ? 1 : 0, evidence: uniq(interviewHits, 3) },
    sensitive_data: { value: Math.min(sensitive.length, 3), evidence: uniq(sensitive, 4) },
    guarantee_claims: { value: Math.min(guarantee.length, 4), evidence: uniq(guarantee, 4) },
    role_detail: { value: Math.min(roleTerms.length, 12), evidence: roleTerms.slice(0, 5) },
  };

  return {
    text,
    tokens,
    truncated,
    wordCount,
    signals: { urls, emails, emailDomains, phones, salaries, urgency: uniq(urgency), messaging: uniq(messaging) },
    features,
    vector: FEATURE_KEYS.map((k) => features[k].value),
  };
}
