/**
 * Image search results as the backend sends them: an `{"image_search": {...}}`
 * SSE frame during a turn, and an `images` array on an assistant message in a
 * reloaded conversation. Both carry the same normalized payload.
 *
 * The images are Google Images results from third-party websites. Every URL
 * is re-checked here before it reaches an <img> or <a>: the server already
 * filters them, and this is the client refusing to trust the wire.
 */

export interface ImageResult {
  id: string;
  title: string;
  /** Google's thumbnail: small, but loads reliably. Used in the grid. */
  thumbnailUrl: string;
  /** The original file on the publishing site. May refuse hotlinking. */
  imageUrl: string;
  /** The page the image appears on. */
  sourceUrl: string;
  /** The publishing site's name ("Time Out") and host ("www.timeout.com"). */
  source: string | null;
  domain: string | null;
  width: number | null;
  height: number | null;
}

export type ImageSearchStatus = "success" | "empty" | "error";

export interface ImageSearchResult {
  /** The tool call this gallery came from; keys the gallery within a message. */
  id: string;
  query: string;
  status: ImageSearchStatus;
  totalResults: number;
  page: number;
  images: ImageResult[];
  sourceName: string;
  sourceUrl: string;
  retrievedAt: string | null;
  /** True when the results do not show exactly what was asked for. */
  closestMatch: boolean;
  error: { code: string; message: string } | null;
}

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function text(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

function positive(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value > 0
    ? Math.round(value)
    : null;
}

function safeUrl(value: unknown, protocols: string[]): string | null {
  const raw = text(value);
  if (!raw) return null;
  try {
    const url = new URL(raw);
    const host = url.hostname.toLowerCase();
    if (!protocols.includes(url.protocol)) return null;
    if (url.username || url.password) return null;
    if (host === "localhost" || !host.includes(".")) return null;
    // Bare IPv4 / IPv6 addresses are never how a real result is published.
    if (/^[\d.]+$/.test(host) || host.startsWith("[")) return null;
    return url.toString();
  } catch {
    return null;
  }
}

/**
 * An https URL on a public host, or null. https only: an http image on an
 * https page is blocked as mixed content anyway.
 */
export function safeImageUrl(value: unknown): string | null {
  return safeUrl(value, ["https:"]);
}

/** A link to a source page: http or https on a public host, or null. */
export function safeLinkUrl(value: unknown): string | null {
  return safeUrl(value, ["https:", "http:"]);
}

function parseImage(raw: unknown): ImageResult | null {
  if (!isRecord(raw)) return null;
  const id = text(raw.id) ?? (typeof raw.id === "number" ? String(raw.id) : null);
  const thumbnailUrl = safeImageUrl(raw.thumbnail_url) ?? safeImageUrl(raw.image_url);
  const imageUrl = safeImageUrl(raw.image_url) ?? thumbnailUrl;
  if (!id || !thumbnailUrl || !imageUrl) return null;
  const domain = text(raw.domain);
  return {
    id,
    title: text(raw.title) ?? domain ?? "Image result",
    thumbnailUrl,
    imageUrl,
    sourceUrl: safeLinkUrl(raw.source_url) ?? imageUrl,
    source: text(raw.source) ?? domain,
    domain,
    width: positive(raw.width),
    height: positive(raw.height),
  };
}

/** Validate one payload; anything malformed is dropped, not shown. */
export function parseImageSearch(raw: unknown, fallbackId = "images"): ImageSearchResult | null {
  if (!isRecord(raw) || raw.type !== "image_search") return null;
  const status = raw.status;
  if (status !== "success" && status !== "empty" && status !== "error") return null;
  const images = Array.isArray(raw.images)
    ? raw.images.map(parseImage).filter((i): i is ImageResult => i !== null)
    : [];
  const error = isRecord(raw.error)
    ? { code: text(raw.error.code) ?? "IMAGE_SEARCH_UNAVAILABLE", message: text(raw.error.message) ?? "" }
    : null;
  return {
    id: text(raw.id) ?? fallbackId,
    query: text(raw.query) ?? "",
    // A "success" whose every image failed validation has nothing to show.
    status: status === "success" && images.length === 0 ? "empty" : status,
    totalResults: positive(raw.total_results) ?? images.length,
    page: positive(raw.page) ?? 1,
    images,
    sourceName: text(raw.source_name) ?? "Google Images",
    sourceUrl: safeLinkUrl(raw.source_url) ?? "https://images.google.com/",
    retrievedAt: text(raw.retrieved_at),
    closestMatch: raw.exact_match === false,
    error,
  };
}

/** Every valid payload in a history entry's `images` array. */
export function parseImageSearchList(raw: unknown): ImageSearchResult[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .map((item, i) => parseImageSearch(item, `images-${i}`))
    .filter((r): r is ImageSearchResult => r !== null);
}

/** Insert a gallery, or replace the earlier one for the same call. */
export function upsertImageSearch(
  list: ImageSearchResult[] | undefined,
  next: ImageSearchResult
): ImageSearchResult[] {
  const current = list ?? [];
  const index = current.findIndex((r) => r.id === next.id);
  if (index < 0) return [...current, next];
  const updated = [...current];
  updated[index] = next;
  return updated;
}

/** Plain-language wording for an error code; never the raw code. */
export function imageErrorText(result: ImageSearchResult): string {
  switch (result.error?.code) {
    case "IMAGE_SEARCH_USER_RATE_LIMITED":
      return "You've searched for a lot of images in a short time. Try again in a few minutes.";
    case "IMAGE_SEARCH_RATE_LIMITED":
      return "Image search is busy right now. Try again in a minute.";
    case "IMAGE_SEARCH_TIMEOUT":
      return "Image search took too long to respond.";
    case "IMAGE_SEARCH_QUOTA_EXCEEDED":
      return "Image search has used up its quota for now.";
    case "IMAGE_SEARCH_NOT_CONFIGURED":
    case "IMAGE_SEARCH_UNAUTHORIZED":
      return "Image search isn't available on this server.";
    default:
      return "Image search is unavailable right now.";
  }
}

/**
 * Run the search again through the backend (never the provider directly: the
 * key stays on the server). Used by Retry and by "Reload images". The
 * server's cache means a repeat within a day costs no provider credit.
 */
export async function fetchImageSearch(
  query: string,
  id: string,
  page = 1,
  signal?: AbortSignal
): Promise<ImageSearchResult> {
  const res = await fetch(`${API_URL}/api/images/search`, {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, page }),
    signal,
  });
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    /* handled below */
  }
  const parsed = parseImageSearch(isRecord(body) ? { ...body, id } : null, id);
  if (parsed) return parsed;
  return {
    id,
    query,
    status: "error",
    totalResults: 0,
    page,
    images: [],
    sourceName: "Google Images",
    sourceUrl: "https://images.google.com/",
    retrievedAt: null,
    closestMatch: false,
    error: {
      code: res.status === 401 ? "UNAUTHENTICATED" : "IMAGE_SEARCH_UNAVAILABLE",
      message: "",
    },
  };
}
