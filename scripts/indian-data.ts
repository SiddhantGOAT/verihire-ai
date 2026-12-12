// Indian internship augmentation set (SYNTHETIC).
// Every posting is composed from hand-written fragment pools. Each pool is partitioned:
// the first ~70% of fragments are only ever used for training rows, the remaining ~30%
// only for test rows, so the held-out Indian split is made of unseen phrasing.
// Company names are fictional. Replace / extend this with hand-collected real postings.

export type Split = "train" | "test";
export interface IndianRow {
  text: string;
  label: 0 | 1;
  category: string;
  split: Split;
}

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const FEES = ["₹499", "₹999", "₹1,499", "Rs. 799", "Rs 1,200", "₹2,500", "INR 1,999", "₹350", "Rs. 1500", "₹599", "₹2,999", "Rs 850"];
const DAILY = ["₹3,000", "₹2,500", "Rs. 5000", "₹1,500", "Rs 4,000", "₹8,000", "₹1,200", "Rs. 2000", "₹6,500", "Rs 3500"];
const MONTHLY = ["₹45,000", "₹60,000", "Rs. 35,000", "₹80,000", "₹55,000", "Rs 40000", "₹30,000", "Rs. 75,000", "₹50,000", "INR 65,000"];
const TG = ["t.me/earn_daily_tasks", "t.me/HR_Priya_official", "@taskmanager_riya", "t.me/workfromhome_jobs24", "t.me/+AbCdEf123", "@hr_neha_desk", "t.me/dailypayout_team", "t.me/onlinejobs_india", "@reception_anjali", "t.me/parttime_hub"];
const SHORT = ["bit.ly/3xJoin", "tinyurl.com/wfh-apply", "cutt.ly/intern2025", "forms.gle/aB3dE9", "rb.gy/k2x9p", "bit.ly/apply-wfh", "shorturl.at/hjK29", "tinyurl.com/job-form", "forms.gle/Qw8LmN2", "cutt.ly/quickjoin"];
const FREEMAIL = ["hr.recruitment2025@gmail.com", "careers.globaltech@gmail.com", "internship.desk@yahoo.com", "hiring.team.india@outlook.com", "priya.hr.jobs@gmail.com", "placement.cell.info@rediffmail.com", "onboarding.hrteam@gmail.com", "jobs.wfh.india@gmail.com", "hr.manager.delhi@yahoo.in", "offerletter.dept@gmail.com"];
const URGENT = ["Limited seats only, hurry!", "Only few seats left. Apply now!", "Offer ends today.", "First come first serve basis.", "Join today, slots filling fast!!", "Last date today – register now.", "Don't miss this chance!", "Reply within 24 hours to confirm your slot.", "Seats filling fast. Act now!", "Closing soon — book your seat.", "Urgent hiring, join immediately!!!", "Only 7 slots left, apply fast."];
const SCAM_CO = ["Global Tech Solutions", "Dream Careers India", "SkillUp Pro Academy", "NextGen Infotech", "Bright Future Consultancy", "EduSpark Internships", "Career Launchpad", "InfoWave Services", "TechNova Learning", "Prime Placement Hub", "Unique Job Point", "Smart Earn Digital"];
const SCAM_ROLE = ["Data Entry Operator", "Web Development Intern", "Digital Marketing Intern", "HR Intern", "Python Intern", "Content Writing Intern", "Online Typing Executive", "Social Media Evaluator", "Data Science Intern", "Business Development Intern", "Graphic Design Intern", "Back Office Executive"];
const HR_NAME = ["Priya Sharma", "Neha Verma", "Rahul Mehta", "Anjali Singh", "Karan Malhotra", "Sneha Reddy", "Pooja Nair", "Amit Tiwari", "Ritika Jain", "Vikram Rao"];

const FEE_LINE = [
  "To confirm your seat, pay a refundable security deposit of {fee}. Amount will be refunded with first stipend.",
  "Registration fee of {fee} is mandatory for all selected candidates (for training material and ID card).",
  "Selected candidates need to pay {fee} as one-time training fee. 100% refundable after completion of internship.",
  "Pay {fee} enrollment charges via UPI/Paytm to receive your offer letter.",
  "A nominal fee of {fee} is charged for certificate and LOR processing.",
  "Laptop and kit will be provided. Courier and insurance charges of {fee} to be paid by candidate in advance.",
  "Kindly deposit {fee} towards document verification charges before joining.",
  "Internship is free, only pay {fee} for the guaranteed placement certificate.",
  "Block your slot by paying {fee} (fully refundable deposit).",
  "Processing fee {fee} to be paid on Google Pay to activate your employee ID.",
  "Candidates have to submit a caution deposit of {fee} which is returned after 30 days.",
  "Just pay {fee} joining amount and start working from tomorrow.",
];
const PERK_LINE = [
  "Guaranteed certificate + letter of recommendation.", "100% placement assistance after internship.", "Govt. registered company. Genuine work.",
  "Offer letter within 2 hours of payment.", "Assured stipend from day one.", "No interview. Direct selection.",
  "ISO certified internship certificate for all.", "Guaranteed job after 1 month.", "Sure-shot selection for everyone who registers.", "Trusted company, 100% genuine.",
];
const ELIG = [
  "Any graduate / undergraduate student can apply.", "12th pass, diploma, B.Tech, B.Com, BA – all are eligible.", "Freshers welcome. No experience required.",
  "Students from any stream and any year.", "Anyone with a laptop or smartphone.", "No skills required, training will be given.",
  "Open for all college students across India.", "Age 18 to 35, no qualification bar.", "No prior knowledge needed.",
];
const TASK_OPEN = [
  "Hello dear, I am {name} from HR team of {co}.", "Hi! We got your number from a job portal.", "🔥 PART TIME JOB OFFER 🔥", "Greetings! Are you looking for a part time job?",
  "Dear candidate, your profile is shortlisted for online part-time work.", "*WORK FROM HOME OPPORTUNITY*", "Hello, this is {name}, recruitment manager.",
  "Good day! We are hiring online promoters.", "💰 EARN FROM HOME 💰", "Namaste, {name} here from {co} hiring desk.", "Hi, may I take 2 minutes of your time? We have a vacancy.",
];
const TASK_WORK = [
  "You just need to like and subscribe YouTube videos.", "Simple task: rate hotels on Google Maps and send screenshot.", "Like Instagram posts of our clients and earn per like.",
  "Give 5-star reviews to products on shopping apps.", "Watch short videos and follow the channels.", "Complete easy tasks from your mobile, only 20 minutes daily.",
  "Add items to cart on our merchant platform to boost sales data.", "Follow celebrity accounts and send screenshots.", "Your work is liking videos of our partner brands.",
  "Just share our promotional posts in your WhatsApp status.", "Rate apps on Play Store, simple tasks from your phone.",
];
const TASK_PAY = [
  "Earn {daily} daily.", "You can earn {daily} to {daily2} per day.", "Payment ₹50 per task, up to {daily} every day.", "Daily income {daily}, paid instantly to your UPI.",
  "Make {daily} a day working just 1-2 hours.", "Get paid ₹150 per like, daily payout guaranteed.", "Salary {daily} per day, instant withdrawal.",
  "Earning {daily} daily is possible with only 30 minutes work.", "Income {daily} per day + bonus, paid every evening.", "Earn upto {monthly} weekly from home.",
];
const TASK_REQ = [
  "No experience needed.", "Anyone can join, age 18+.", "No investment for first 3 tasks.", "No interview, no resume required.", "Students, housewives, anyone can do.",
  "No skills required, only a smartphone.", "No qualification needed. Be your own boss.", "Work from anywhere, no target.", "Without any experience you can start today.",
];
const TASK_HOOK = [
  "Message our receptionist on Telegram: {tg}", "Join Telegram group to receive tasks: {tg}", "Contact on WhatsApp only: {wa}", "Click to start: {short}",
  "To receive salary, add our manager on Telegram {tg} and send code 1024.", "Prepaid tasks give 30% commission – recharge your account to unlock.",
  "Send your UPI ID and bank account details to receive payment.", "DM on Telegram {tg} for task link. WhatsApp {wa} for doubts.",
  "Reply YES on WhatsApp {wa} to get your first task.", "Register here {short} and share OTP with our agent for verification.", "Top-up ₹1,000 to unlock VIP tasks with double profit.",
];
const DE_WORK = [
  "Simple typing work from home – convert scanned pages into MS Word.", "Online form filling job, copy-paste work only.", "Captcha entry and data entry work available.",
  "SMS sending job / ad posting job from your mobile.", "Handwriting work and data entry projects available at home.", "Offline typing project: type 300 pages in 15 days.",
  "Excel data entry, just copy paste from PDF.", "Part time back office work, 2 hours a day from home.", "Pencil packing and data entry work from home.", "Resume typing project, no target and no time limit.",
];
const DE_PAY = [
  "Earn {monthly} per month.", "Payment ₹40 per page, earn {daily} per day.", "Weekly payout. Make {daily} daily.", "Income {monthly} monthly guaranteed.",
  "Salary {monthly} + incentives. Daily payment.", "Earn {daily} per day without any target.", "Get paid ₹15 per form, {monthly} a month possible.", "Fixed salary {monthly}, paid weekly.",
];
const DE_HOOK = [
  "Registration charges {fee} for software ID and password.", "Company will provide work after security deposit of {fee} (refundable).", "Send Aadhaar card and PAN card photo for agreement.",
  "Pay {fee} for project file and legal agreement.", "Membership fee {fee} only, lifetime work guaranteed.", "Apply through {short} and pay {fee} activation charges.",
  "ID activation amount {fee}. Work starts same day.", "Share bank passbook and Aadhaar for salary account opening.", "One-time payment {fee} for typing software.",
];
const WA_OPEN = [
  "Dear Candidate, Congratulations! Your resume has been shortlisted by a leading MNC for the post of {role}.",
  "CONGRATULATIONS!! You are selected for {role} in a top IT company through campus database.",
  "Hello, I am {name}, senior HR. Your profile from a job portal is selected for {role} (backdoor entry).",
  "Greetings from {co}. We are pleased to inform you that you have been selected for {role} without interview.",
  "Dear Student, a reputed multinational company has approved your profile for the role of {role}.",
  "Hi, {name} this side from HR department. We have direct joining for {role} in a Fortune 500 company.",
  "Attention candidate: direct recruitment for {role} in airport / bank / IT sector.",
  "Your application for {role} is APPROVED. Offer letter is ready.",
];
const WA_ASK = [
  "Send your Aadhaar card, PAN card and bank passbook copy on WhatsApp {wa}.", "Do not call, WhatsApp only: {wa}.", "Share OTP received on your mobile to complete verification.",
  "Pay {fee} for offer letter and background verification.", "Submit {fee} security money for laptop dispatch; refundable in first salary.", "Kindly send documents and {fee} processing fee to confirm joining.",
  "Chat with HR on WhatsApp {wa} for interview-free joining.", "Deposit {fee} for uniform and ID card before joining date.", "Send passport copy and debit card front photo for salary account.",
];
const SUBTLE_HOOK = [
  "Selected interns must complete a mandatory pre-joining training program (fee {fee}, adjusted in final stipend).",
  "A refundable security deposit of {fee} is collected to ensure commitment.",
  "Interns are required to purchase the project toolkit ({fee}) from our partner portal.",
  "Offer letter will be released after payment of onboarding charges of {fee}.",
  "Stipend is performance based; registration amount {fee} is applicable for ID creation.",
  "Onboarding call will be held on Telegram. Keep {fee} ready for the certification fee.",
  "Shortlisted students will be added to WhatsApp group; enrollment amount {fee} to be paid within 24 hours.",
  "Note: internship kit and course access cost {fee}, payable once after selection.",
  "Certificate will be issued only after the documentation charge of {fee} is cleared.",
  "To avoid dropouts we take {fee} as commitment fee which is returned on completion.",
];
const SUBTLE_BODY = [
  "We are looking for motivated interns to join our team. You will work on live projects under mentor guidance and attend weekly review calls.",
  "This is a remote internship with flexible timings. Interns will get exposure to real client projects and industry tools.",
  "As an intern you will assist the team with research, documentation and small development tasks. Training sessions are included.",
  "Work on capstone projects, attend live masterclasses and get an industry-recognised certificate on completion.",
  "Interns will be assigned a mentor and a mini project. Top performers get a pre-placement offer and a stipend.",
  "Join our virtual internship program. Learn by doing, build your portfolio and receive a letter of recommendation.",
  "The role involves supporting our operations team remotely. Daily tasks are shared on the group and reviewed by a team lead.",
];
const OFFER_ASK = [
  "To proceed, kindly pay {fee} towards document verification.", "You are required to deposit {fee} as refundable training fee before the joining date.",
  "Please transfer {fee} for your laptop security deposit to the account shared by our finance team.", "Pay the registration fee of {fee} today to generate your employee code.",
  "Complete the onboarding by remitting {fee} for background check charges.", "A payment of {fee} is needed to release your appointment letter.",
  "Kindly pay {fee} for medical and insurance formalities.", "Your seat will be cancelled if the joining fee of {fee} is not paid within 24 hours.",
];

const CO: [string, string, string][] = [
  ["Zentrix Labs", "zentrixlabs.in", "developer tools for small engineering teams"],
  ["Kaveri Analytics", "kaverianalytics.com", "demand forecasting software for retailers"],
  ["BlueKite Software", "bluekite.io", "billing and inventory apps for kirana stores"],
  ["Mitra Health", "mitrahealth.in", "a teleconsultation platform for tier-2 cities"],
  ["Paperboat Studio", "paperboatstudio.in", "brand identity and packaging design"],
  ["Lumen Edtech", "lumenedtech.com", "adaptive practice tests for school students"],
  ["GreenGrid Energy", "greengrid.co.in", "rooftop solar monitoring hardware"],
  ["Tarang Media", "tarangmedia.in", "regional-language podcasts and video explainers"],
  ["Nimbus Fintech", "nimbusfin.com", "expense management for startups"],
  ["Orbit Robotics", "orbitrobotics.in", "warehouse automation robots"],
  ["Saffron Foods", "saffronfoods.co.in", "ready-to-cook meal kits"],
  ["CodeNest Technologies", "codenest.dev", "custom web and mobile applications for SMEs"],
  ["Vayu Logistics", "vayulogistics.in", "last-mile delivery software"],
  ["Pixelwala Design", "pixelwala.com", "UI/UX design for consumer apps"],
  ["Aarohan Foundation", "aarohan.org", "after-school learning centres for government school children"],
  ["Sagarmatha Labs", "sagarmathalabs.ai", "speech recognition for Indian languages"],
];
const ROLES: [string, string[], string[]][] = [
  ["Frontend Development Intern", ["Build reusable UI components in React", "Fix bugs reported by the QA team", "Work with designers to implement responsive pages", "Write unit tests for new features"], ["HTML, CSS and JavaScript", "React basics", "Git"]],
  ["Data Analyst Intern", ["Clean and analyse sales data using SQL and Excel", "Build weekly dashboards in Power BI", "Present findings to the product team", "Document data definitions"], ["SQL", "MS Excel", "Python (pandas)"]],
  ["Content Writing Intern", ["Write two blog posts a week on assigned topics", "Edit and proofread website copy", "Research keywords with the SEO team", "Maintain the content calendar"], ["English proficiency (written)", "Creative writing", "Basic SEO"]],
  ["Marketing Intern", ["Plan and schedule social media posts", "Track campaign performance in Google Analytics", "Coordinate with freelance designers", "Prepare a monthly marketing report"], ["Social media marketing", "Canva", "Communication skills"]],
  ["Backend Development Intern", ["Develop REST APIs in Node.js", "Write database queries and migrations for PostgreSQL", "Review pull requests from other interns", "Add logging and monitoring to services"], ["Node.js or Python", "SQL", "Understanding of REST"]],
  ["Human Resources Intern", ["Screen resumes and schedule interviews", "Maintain the applicant tracking sheet", "Help organise onboarding sessions", "Draft job descriptions with hiring managers"], ["MS Office", "Communication skills", "Attention to detail"]],
  ["Machine Learning Intern", ["Train and evaluate text classification models", "Prepare datasets and write data loaders", "Run experiments and report metrics", "Read and summarise relevant research papers"], ["Python", "PyTorch or TensorFlow", "Basic statistics"]],
  ["Graphic Design Intern", ["Design social media creatives and banners", "Prepare print-ready brochures", "Maintain the brand asset library", "Create illustrations for the product blog"], ["Adobe Photoshop", "Adobe Illustrator", "Figma"]],
  ["Business Development Intern", ["Research prospective clients and build lead lists", "Assist the sales team on discovery calls", "Update the CRM after every conversation", "Prepare proposal decks"], ["Spoken English", "MS Excel", "Market research"]],
  ["Android Development Intern", ["Implement new screens in Kotlin", "Integrate REST APIs using Retrofit", "Fix crashes reported on Play Console", "Write instrumentation tests"], ["Kotlin or Java", "Android Studio", "Git"]],
  ["Finance and Accounts Intern", ["Assist with monthly bookkeeping in Tally", "Reconcile vendor invoices and bank statements", "Prepare GST filing working sheets", "Support the statutory audit team"], ["Accounting basics", "Tally", "MS Excel"]],
  ["UI/UX Design Intern", ["Create wireframes and prototypes in Figma", "Run usability tests with five users per sprint", "Maintain the design system", "Work with developers during handoff"], ["Figma", "User research", "Wireframing"]],
  ["Operations Intern", ["Track daily order fulfilment and escalate delays", "Coordinate with delivery partners", "Maintain inventory sheets", "Prepare a weekly operations summary"], ["MS Excel", "Coordination", "Hindi and English"]],
  ["Embedded Systems Intern", ["Write firmware in C for STM32 boards", "Test sensor modules and log results", "Assist with PCB bring-up", "Document test procedures"], ["C programming", "Microcontrollers", "Basic electronics"]],
];
const STIPEND = ["₹8,000", "₹10,000", "₹12,000", "₹15,000", "Rs. 5,000", "₹20,000", "₹6,000 - ₹10,000", "₹25,000", "₹7,500", "Rs. 18,000", "₹4,000", "₹30,000"];
const LOC = ["Bengaluru", "Pune", "Hyderabad", "Work from home", "Gurugram", "Chennai", "Mumbai", "Remote", "Noida", "Kochi", "Ahmedabad", "Indore"];
const DUR = ["2 months", "3 months", "6 months", "4 months", "8 weeks", "12 weeks", "5 months"];
const DATES = ["15 July", "30 June", "5 August", "20 May", "10 September", "28 February", "12 January", "25 March", "1 November"];
const ABOUT = [
  "{c} is a Bengaluru-based startup building {p}.", "About us: {c} is a 25-member team working on {p}. Founded in 2019.",
  "{c} is a Pune-headquartered company that builds {p}.", "Who we are: a seed-funded startup working on {p}, incubated at IIT Madras Research Park.",
  "About the company: {c} builds {p}. Our clients include hospitals, schools and D2C brands across India.", "{c} was founded in 2016 and works on {p}. We are a team of 60 across Hyderabad and Mumbai.",
  "{c} is a bootstrapped firm focused on {p}. Our team has shipped products for over 40 clients.", "We are an early-stage startup building {p}; our mission is to make it affordable for small businesses.",
  "About {c}: we are a company of engineers and designers creating {p}. Headquartered in Gurugram.",
];
const PROCESS = [
  "Selection process: resume shortlisting, a take-home assignment and one technical interview.", "Shortlisted candidates will be invited for a 30-minute video interview.",
  "Process: online assessment followed by an interview with the team lead.", "We review every application; shortlisted students will get a short assignment and an HR round.",
  "Interview will be on Google Meet. Please attach your resume and portfolio.", "Selection is through an aptitude test and a personal interview on campus.",
  "Apply with your CV and a short cover letter; interviews happen every Friday.", "Two rounds: a screening call and a technical round with a senior engineer.",
];
const LEGIT_EXTRA = [
  "We never charge any fee from candidates at any stage.", "Immediate joiners preferred.", "PPO based on performance.", "Freshers can apply.",
  "Certificate and letter of recommendation on successful completion.", "No fees of any kind.", "Number of openings: 3", "5 days a week, flexible work hours.",
  "Final-year and pre-final-year students (B.Tech/B.E./BCA/MCA) preferred.", "Women wanting to restart their career can also apply.", "Informal dress code and free snacks at the office.",
];
const LEGIT_MONEY = [
  "Performance bonus of up to ₹5,000 on project completion.", "Travel allowance of ₹2,000 per month for in-office days.", "PPO with a CTC of ₹6 LPA for top performers.",
  "Stipend is credited by the 7th of every month; ₹12,000 for the first month and ₹15,000 after the mid-term review.", "Relocation support of ₹10,000 for outstation interns.",
  "Internet reimbursement of ₹500 per month for remote interns.", "Meal card worth ₹2,200 per month in addition to the stipend.", "Incentives of ₹1,000 per closed lead, paid with the monthly stipend.",
  "Full-time offer of ₹4.5 LPA to ₹7 LPA possible after the internship.", "Stipend of Rs. 8,000 per month plus Rs. 1,500 conveyance.", "Best intern award of ₹10,000 at the end of the programme.",
  "Earn a stipend every month, paid by bank transfer after TDS as applicable.",
];
const STUDENT = ["Aditi", "Rohan", "Meera", "Arjun", "Fatima", "Siddharth", "Ishita", "Naveen", "Tanvi", "Harsh"];

export function generateIndian(seed = 7): IndianRow[] {
  const rows: IndianRow[] = [];
  const seen = new Set<string>();

  const run = (split: Split, nScam: number, nReal: number) => {
    const rnd = mulberry32(seed + (split === "train" ? 0 : 991));
    const any = <T,>(a: T[]): T => a[Math.floor(rnd() * a.length)];
    // split-aware pick: train rows draw from the first 70% of a pool, test rows from the rest
    const p = <T,>(a: T[]): T => {
      const cut = Math.ceil(a.length * 0.7);
      const part = split === "train" ? a.slice(0, cut) : a.slice(cut);
      return part[Math.floor(rnd() * part.length)];
    };
    const phone = () => `${any(["9", "8", "7", "6"])}${Array.from({ length: 9 }, () => Math.floor(rnd() * 10)).join("")}`;
    const wa = () => any([`+91 ${phone()}`, phone(), `wa.me/91${phone()}`, `+91-${phone()}`]);
    const fill = (s: string) =>
      s.replace(/\{(\w+)\}/g, (_, k: string) => {
        switch (k) {
          case "fee": return any(FEES);
          case "daily": case "daily2": return any(DAILY);
          case "monthly": return any(MONTHLY);
          case "tg": return p(TG);
          case "short": return p(SHORT);
          case "wa": return wa();
          case "name": return p(HR_NAME);
          case "co": return p(SCAM_CO);
          case "role": return p(SCAM_ROLE);
          default: return k;
        }
      });
    const maybe = (prob: number, s: string) => (rnd() < prob ? s : "");
    const join = (parts: string[], sep = "\n") => parts.filter(Boolean).join(sep);
    const shout = (s: string) => (rnd() < 0.3 ? s.toUpperCase() : s);

    const scam: Record<string, () => string> = {
      fee_trap: () =>
        fill(join([
          shout(`${p(SCAM_CO)} is hiring ${p(SCAM_ROLE)}s (Work From Home)`),
          `Stipend: ${any(MONTHLY)} per month + certificate`,
          `Eligibility: ${p(ELIG)}`,
          p(FEE_LINE),
          p(PERK_LINE),
          any([`Contact HR on WhatsApp: {wa}`, `Apply: {short}`, `Mail your details to ${p(FREEMAIL)}`, `Telegram: {tg}`]),
          maybe(0.7, p(URGENT)),
        ])),
      telegram_task: () =>
        fill(join([p(TASK_OPEN), p(TASK_WORK), p(TASK_PAY), p(TASK_REQ), p(TASK_HOOK), maybe(0.5, p(URGENT))], any(["\n", " ", "\n\n"]))),
      data_entry: () =>
        fill(join([
          shout(`Urgent requirement: ${any(["50", "100", "25", "200"])} candidates for home based work`),
          p(DE_WORK),
          p(DE_PAY),
          p(ELIG),
          p(DE_HOOK),
          any([`Call / WhatsApp {wa}`, `Email: ${p(FREEMAIL)}`, `Apply now: {short}`]),
          maybe(0.6, p(URGENT)),
        ])),
      whatsapp_recruiter: () =>
        fill(join([p(WA_OPEN), `Salary: ${any(MONTHLY)} per month. ${p(PERK_LINE)}`, p(WA_ASK), maybe(0.5, p(WA_ASK)), maybe(0.6, p(URGENT)), maybe(0.5, `Regards, {name}`)])),
      subtle_fee: () =>
        fill(join([
          `${p(SCAM_CO)} – ${p(SCAM_ROLE)} (Remote)`,
          `About the internship: ${p(SUBTLE_BODY)}`,
          `Stipend: ${any(STIPEND)} per month | Duration: ${any(DUR)}`,
          `Perks: Certificate, Letter of recommendation, Flexible work hours`,
          p(SUBTLE_HOOK),
          any([`Apply: {short}`, `Send your resume to ${p(FREEMAIL)}`, `Queries on WhatsApp: {wa}`]),
        ])),
      fake_offer: () =>
        fill(join([
          `Subject: Offer Letter – {role}`,
          `Dear Candidate,`,
          `Congratulations! You have been selected for the {role} position at {co} based on your online profile. CTC: ${any(["4.5 LPA", "6 LPA", "3.6 LPA", "8 LPA", "5.2 LPA"])}.`,
          maybe(0.6, p(PERK_LINE)),
          p(OFFER_ASK),
          maybe(0.5, p(WA_ASK)),
          `Regards,\n{name}\nHR Manager\n${p(FREEMAIL)}`,
        ])),
    };

    const bullets = (items: string[], style: string) => items.map((it, i) => (style === "num" ? `${i + 1}. ${it}` : `- ${it}`)).join("\n");
    const real: Record<string, () => string> = {
      internshala_style: () => {
        const [c, d, prod] = p(CO);
        const [role, resp, skills] = p(ROLES);
        const dur = any(DUR);
        return join([
          `${role} at ${c}`,
          `Location: ${any(LOC)}`,
          `Start date: Immediately | Duration: ${dur} | Stipend: ${any(STIPEND)} /month | Apply by: ${any(DATES)}`,
          `\nAbout ${c}\n${p(ABOUT).replace("{c}", c).replace("{p}", prod)}`,
          `\nAbout the internship\nSelected intern's day-to-day responsibilities include:\n${bullets(resp.slice(0, 3 + Math.floor(rnd() * 2)), "num")}`,
          `\nSkill(s) required: ${skills.join(", ")}`,
          `\nWho can apply\nOnly those candidates can apply who:\n1. are available for the ${any(["work from home", "full time (in-office)", "part time"])} internship\n2. are available for duration of ${dur}\n3. have relevant skills and interests`,
          `\nPerks: Certificate, Letter of recommendation, ${any(["Flexible work hours", "5 days a week", "Informal dress code"])}`,
          maybe(0.55, p(LEGIT_MONEY)),
          `Number of openings: ${1 + Math.floor(rnd() * 5)}`,
          `Website: https://${any(["www.", ""])}${d}`,
        ]);
      },
      linkedin_style: () => {
        const [c, d, prod] = p(CO);
        const [role, resp, skills] = p(ROLES);
        return join([
          `${c} · ${any(LOC)} (${any(["Hybrid", "On-site", "Remote"])})`,
          role,
          `\nAbout the job\n${p(ABOUT).replace("{c}", c).replace("{p}", prod)} We're looking for a ${role} to join us for ${any(DUR)}.`,
          `\nWhat you'll do\n${bullets(resp, "dash")}`,
          `\nWhat we're looking for\n${bullets(skills, "dash")}\n- ${p(LEGIT_EXTRA)}`,
          `\nStipend: ${any(STIPEND)} per month. ${maybe(0.6, p(LEGIT_MONEY))}`,
          p(PROCESS),
          `Apply at https://${d}/careers or write to careers@${d}.`,
        ]);
      },
      campus_forward: () => {
        const [c, d, prod] = p(CO);
        const [role, resp, skills] = p(ROLES);
        return join([
          `${any(["Hi all,", "Hello everyone,", "Internship opportunity:", "Sharing an opening from our alumni network."])} ${c} (${prod}) is hiring ${1 + Math.floor(rnd() * 4)} ${role}s for ${any(DUR)}.`,
          `Stipend ${any(STIPEND)}/month. Location: ${any(LOC)}. ${maybe(0.5, p(LEGIT_MONEY))}`,
          `Work: ${resp[0]}; ${resp[1].toLowerCase()}.`,
          `Eligibility: 2nd/3rd year students comfortable with ${skills[0]}.`,
          `Interested folks can send their resume to ${any(STUDENT).toLowerCase()}@${d} by ${any(DATES)}. ${p(PROCESS)}`,
          maybe(0.6, p(LEGIT_EXTRA)),
          maybe(0.25, `Selected interns will be added to a WhatsApp group for coordination.`),
        ]);
      },
      small_startup_gmail: () => {
        const [c, , prod] = p(CO);
        const [role, resp, skills] = p(ROLES);
        return join([
          `We are a small team at ${c} working on ${prod} and we need a ${role} for ${any(DUR)}.`,
          `${any(["This is an unpaid internship with a certificate and a letter of recommendation.", `Stipend: ${any(STIPEND)} per month.`])}`,
          `You will: ${resp[0].toLowerCase()} and ${resp[2].toLowerCase()}.`,
          `Skills: ${skills.join(", ")}.`,
          maybe(0.4, p(LEGIT_MONEY)),
          `Send your resume and portfolio to ${c.toLowerCase().replace(/[^a-z]/g, "")}.team@gmail.com. ${p(PROCESS)}`,
          maybe(0.5, p(LEGIT_EXTRA)),
        ]);
      },
      hiring_challenge: () => {
        const [c, d, prod] = p(CO);
        const [role, , skills] = p(ROLES);
        return join([
          `${c} Campus Hiring Challenge – ${role}`,
          `${p(ABOUT).replace("{c}", c).replace("{p}", prod)}`,
          `Rounds: 1) online quiz 2) ${any(["case study submission", "coding round", "design task"])} 3) interview with the founders.`,
          `Eligibility: students graduating in ${any(["2025", "2026", "2027"])} from any recognised college. Skills tested: ${skills.join(", ")}.`,
          `Rewards: internship offer with stipend of ${any(STIPEND)} per month for the top ${2 + Math.floor(rnd() * 8)} participants.`,
          maybe(0.5, p(LEGIT_MONEY)),
          `Registration is free. Deadline: ${any(DATES)}. Details: https://${d}/challenge`,
        ]);
      },
      hr_email: () => {
        const [c, d] = p(CO);
        const [role] = p(ROLES);
        const hr = any(STUDENT);
        return join([
          `Hi ${any(STUDENT)},`,
          `Thanks for applying to the ${role} role at ${c}. We liked your resume and would like to invite you for a ${any(["30-minute", "45-minute"])} interview over Google Meet on ${any(DATES)}.`,
          `Please reply with your availability and an updated resume. ${p(PROCESS)}`,
          maybe(0.6, `The internship is for ${any(DUR)} with a stipend of ${any(STIPEND)} per month. ${maybe(0.5, p(LEGIT_MONEY))}`),
          maybe(0.4, p(LEGIT_EXTRA)),
          `Regards,\n${hr}\nTalent Acquisition, ${c}\n${hr.toLowerCase()}@${d} | https://${d}`,
        ]);
      },
    };

    const emit = (gens: Record<string, () => string>, label: 0 | 1, n: number) => {
      const keys = Object.keys(gens);
      let made = 0;
      let guard = 0;
      while (made < n && guard++ < n * 40) {
        const category = keys[made % keys.length];
        const text = gens[category]();
        if (seen.has(text)) continue;
        seen.add(text);
        rows.push({ text, label, category, split });
        made++;
      }
    };
    emit(scam, 1, nScam);
    emit(real, 0, nReal);
  };

  run("train", 300, 215);
  run("test", 120, 85);
  return rows;
}
