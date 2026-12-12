import { analyzeWith, type Analysis, type ModelBundle } from "./explain";

let modelPromise: Promise<ModelBundle> | null = null;

function isModelBundle(value: unknown): value is ModelBundle {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Record<string, unknown>;
  return (
    typeof candidate.version === "string" &&
    typeof candidate.trainedAt === "string" &&
    typeof candidate.text === "object" &&
    candidate.text !== null &&
    typeof candidate.meta === "object" &&
    candidate.meta !== null
  );
}

async function loadModel(): Promise<ModelBundle> {
  const response = await fetch("/verihire-model.json");
  if (!response.ok) throw new Error(`The risk model could not be loaded (${response.status}).`);

  const value: unknown = await response.json();
  if (!isModelBundle(value)) throw new Error("The downloaded risk model is invalid.");
  return value;
}

export async function analyzeInBrowser(text: string): Promise<Analysis> {
  if (!modelPromise) {
    modelPromise = loadModel().catch((error: unknown) => {
      modelPromise = null;
      throw error;
    });
  }
  return analyzeWith(await modelPromise, text);
}
