export type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };

/**
 * Pull a JSON object out of an LLM reply. Handles bare JSON, fenced code blocks
 * and a sentence before or after the object.
 */
export function extractJsonObject(text: string): Record<string, JsonValue> | undefined {
  const candidates = new Set<string>();
  const trimmed = text.trim();
  candidates.add(trimmed);

  const startFence = trimmed.indexOf("```");
  if (startFence !== -1) {
    const contentStart = startFence + 3;
    const endFence = trimmed.indexOf("```", contentStart);
    if (endFence !== -1) {
      let block = trimmed.slice(contentStart, endFence);
      if (block.toLowerCase().startsWith("json")) {
        block = block.slice(4);
      }
      candidates.add(block.trim());
    }
  }

  const first = trimmed.indexOf("{");
  const last = trimmed.lastIndexOf("}");
  if (first >= 0 && last > first) candidates.add(trimmed.slice(first, last + 1));

  for (const candidate of candidates) {
    const parsed = tryParseObject(candidate);
    if (parsed) return parsed;
  }
  return undefined;
}

function tryParseObject(text: string): Record<string, JsonValue> | undefined {
  try {
    const value: unknown = JSON.parse(text);
    if (value !== null && typeof value === "object" && !Array.isArray(value)) {
      return value as Record<string, JsonValue>;
    }
  } catch {
    // Not JSON: try the next candidate.
  }
  return undefined;
}

/** Read a string field from a JSON object, falling back when it is missing or not a string. */
export function stringField(record: Record<string, JsonValue>, key: string, fallback = ""): string {
  const value = record[key];
  return typeof value === "string" ? value : fallback;
}

/** Read a boolean field from a JSON object, falling back when it is missing or not a boolean. */
export function booleanField(record: Record<string, JsonValue>, key: string, fallback = false): boolean {
  const value = record[key];
  return typeof value === "boolean" ? value : fallback;
}

/** Read a string array field from a JSON object. */
export function stringArrayField(record: Record<string, JsonValue>, key: string): string[] {
  const value = record[key];
  if (!Array.isArray(value)) return [];
  return value.filter((entry): entry is string => typeof entry === "string");
}
