import { index, pgTable, real, serial, text, timestamp, varchar } from "drizzle-orm/pg-core";

// One row per analysed posting. History is scoped to an anonymous per-browser id so
// people never see text that someone else pasted.
export const scans = pgTable(
  "scans",
  {
    id: serial("id").primaryKey(),
    clientId: varchar("client_id", { length: 64 }).notNull(),
    source: varchar("source", { length: 16 }).notNull().default("text"),
    sourceUrl: text("source_url"),
    title: varchar("title", { length: 120 }).notNull(),
    text: text("text").notNull(),
    score: real("score").notNull(),
    band: varchar("band", { length: 8 }).notNull(),
    pText: real("p_text").notNull(),
    pMeta: real("p_meta").notNull(),
    modelVersion: varchar("model_version", { length: 24 }).notNull(),
    // user-confirmed label ("scam" | "legit"), kept for future retraining
    feedback: varchar("feedback", { length: 8 }),
    createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
  },
  (t) => [index("scans_client_idx").on(t.clientId, t.createdAt)],
);

export type Scan = typeof scans.$inferSelect;
