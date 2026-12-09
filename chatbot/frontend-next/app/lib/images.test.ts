import { describe, expect, it } from "vitest";
import {
  imageErrorText,
  parseImageSearch,
  parseImageSearchList,
  safeImageUrl,
  safeLinkUrl,
  upsertImageSearch,
} from "./images";

const raw = (over: Record<string, unknown> = {}) => ({
  type: "image_search",
  id: "call-1",
  query: "mountains",
  status: "success",
  total_results: 1,
  page: 1,
  provider: "serper",
  source_name: "Google Images",
  source_url: "https://images.google.com/",
  retrieved_at: "2026-12-08T10:00:00+00:00",
  exact_match: true,
  error: null,
  images: [
    {
      id: "abc123",
      title: "Snowy mountain peak",
      thumbnail_url: "https://encrypted-tbn0.gstatic.com/images?q=tbn:1",
      image_url: "https://media.example.com/peak.jpg",
      source_url: "https://www.example.com/mountains",
      source: "Example Travel",
      domain: "www.example.com",
      width: 1200,
      height: 800,
    },
  ],
  ...over,
});

describe("URL checks", () => {
  it("accepts https images on any public host", () => {
    expect(safeImageUrl("https://media.example.com/x.jpg")).toBe("https://media.example.com/x.jpg");
    expect(safeImageUrl("http://media.example.com/x.jpg")).toBeNull();
    expect(safeImageUrl("javascript:alert(1)")).toBeNull();
    expect(safeImageUrl("data:image/png;base64,AAA")).toBeNull();
    expect(safeImageUrl("https://localhost/x.jpg")).toBeNull();
    expect(safeImageUrl("https://127.0.0.1/x.jpg")).toBeNull();
    expect(safeImageUrl("https://user:pw@example.com/x.jpg")).toBeNull();
    expect(safeImageUrl(42)).toBeNull();
  });

  it("lets source links be http, but nothing else", () => {
    expect(safeLinkUrl("http://old.example.com/page")).toBe("http://old.example.com/page");
    expect(safeLinkUrl("javascript:alert(1)")).toBeNull();
  });
});

describe("parseImageSearch", () => {
  it("maps the wire payload onto the client model", () => {
    const result = parseImageSearch(raw())!;
    expect(result.id).toBe("call-1");
    expect(result.status).toBe("success");
    expect(result.sourceName).toBe("Google Images");
    expect(result.images[0]).toMatchObject({
      id: "abc123",
      thumbnailUrl: "https://encrypted-tbn0.gstatic.com/images?q=tbn:1",
      imageUrl: "https://media.example.com/peak.jpg",
      sourceUrl: "https://www.example.com/mountains",
      source: "Example Travel",
      domain: "www.example.com",
    });
  });

  it("drops images with no usable URL", () => {
    const result = parseImageSearch(
      raw({
        images: [
          { id: "bad", thumbnail_url: "http://x.example.com/a.jpg", image_url: "javascript:alert(1)" },
          ...raw().images,
        ],
      })
    )!;
    expect(result.images.map((i) => i.id)).toEqual(["abc123"]);
  });

  it("treats a success with no usable images as empty", () => {
    expect(parseImageSearch(raw({ images: [] }))!.status).toBe("empty");
  });

  it("reads exact_match: false as a closest-match gallery", () => {
    expect(parseImageSearch(raw())!.closestMatch).toBe(false);
    expect(parseImageSearch(raw({ exact_match: false }))!.closestMatch).toBe(true);
  });

  it("rejects anything that is not an image_search payload", () => {
    expect(parseImageSearch(null)).toBeNull();
    expect(parseImageSearch({ ...raw(), type: "weather" })).toBeNull();
    expect(parseImageSearch({ ...raw(), status: "weird" })).toBeNull();
  });

  it("keeps the error code and words it plainly", () => {
    const result = parseImageSearch(
      raw({ status: "error", images: [], error: { code: "IMAGE_SEARCH_QUOTA_EXCEEDED", message: "x" } })
    )!;
    expect(result.error?.code).toBe("IMAGE_SEARCH_QUOTA_EXCEEDED");
    expect(imageErrorText(result)).toBe("Image search has used up its quota for now.");
  });
});

describe("history and upsert", () => {
  it("parses a history entry's images array, skipping junk", () => {
    expect(parseImageSearchList([raw(), "junk", { type: "x" }])).toHaveLength(1);
    expect(parseImageSearchList(undefined)).toEqual([]);
  });

  it("replaces the gallery for the same call and appends a new one", () => {
    const a = parseImageSearch(raw())!;
    const b = parseImageSearch(raw({ id: "call-2" }))!;
    const list = upsertImageSearch(upsertImageSearch(undefined, a), b);
    expect(list.map((r) => r.id)).toEqual(["call-1", "call-2"]);
    const replaced = upsertImageSearch(list, { ...a, query: "lakes" });
    expect(replaced.map((r) => r.query)).toEqual(["lakes", "mountains"]);
  });
});
