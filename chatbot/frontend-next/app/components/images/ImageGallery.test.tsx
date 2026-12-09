import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ImageSearchResult } from "@/app/lib/images";
import MessageBubble, { type Message } from "../chat/MessageBubble";
import ImageGallery from "./ImageGallery";
import ImageGallerySkeleton from "./ImageGallerySkeleton";

const NOW = Date.parse("2026-12-08T12:00:00Z");

function gallery(over: Partial<ImageSearchResult> = {}): ImageSearchResult {
  return {
    id: "call-1",
    query: "mountains",
    status: "success",
    totalResults: 3,
    page: 1,
    sourceName: "Google Images",
    sourceUrl: "https://images.google.com/",
    retrievedAt: new Date(NOW - 60_000).toISOString(),
    closestMatch: false,
    error: null,
    images: [1, 2, 3].map((n) => ({
      id: String(n),
      title: `Mountain ${n}`,
      thumbnailUrl: `https://encrypted-tbn0.gstatic.com/images?q=tbn:${n}`,
      imageUrl: `https://media.example.com/mountain-${n}.jpg`,
      sourceUrl: `https://www.example.com/mountains/${n}`,
      source: n === 1 ? "Example Travel" : null,
      domain: "www.example.com",
      width: 1200,
      height: 800,
    })),
    ...over,
  };
}

/** What POST /api/images/search answers with. */
function apiBody(query: string) {
  return {
    type: "image_search",
    query,
    status: "success",
    total_results: 1,
    page: 1,
    source_name: "Google Images",
    source_url: "https://images.google.com/",
    retrieved_at: new Date(NOW).toISOString(),
    exact_match: true,
    error: null,
    images: [
      {
        id: "fresh",
        title: "Fresh mountain",
        thumbnail_url: "https://encrypted-tbn0.gstatic.com/images?q=tbn:fresh",
        image_url: "https://media.example.com/fresh.jpg",
        source_url: "https://www.example.com/fresh",
        source: "Example",
        domain: "www.example.com",
      },
    ],
  };
}

let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
    const { query } = JSON.parse(String(init?.body ?? "{}"));
    return new Response(JSON.stringify(apiBody(query)), { status: 200 });
  });
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("ImageGallery", () => {
  it("renders real, lazy-loaded thumbnails in a two-column grid", () => {
    render(<ImageGallery result={gallery()} />);

    const images = screen.getAllByRole("img");
    expect(images).toHaveLength(3);
    expect(images[0].getAttribute("src")).toBe("https://encrypted-tbn0.gstatic.com/images?q=tbn:1");
    expect(images[0].getAttribute("alt")).toBe("Mountain 1");
    expect(images[0].getAttribute("loading")).toBe("lazy");
    expect(screen.getByText("Mountain 2")).toBeTruthy();
    const list = screen.getByRole("list");
    expect(list.className).toContain("grid-cols-2");
    expect(list.closest("section")!.className).toContain("max-w-2xl");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("credits every image's site, and the search source", () => {
    render(<ImageGallery result={gallery()} />);

    expect(screen.getAllByText("www.example.com")).toHaveLength(3);
    const link = screen.getByRole("link", { name: "Google Images" });
    expect(link.getAttribute("href")).toBe("https://images.google.com/");
    expect(link.getAttribute("target")).toBe("_blank");
    expect(link.getAttribute("rel")).toContain("noopener");
  });

  it("opens a larger preview with a link to the source page, and closes on Escape", () => {
    render(<ImageGallery result={gallery()} />);

    fireEvent.click(screen.getByRole("button", { name: "Open larger view: Mountain 1" }));
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByRole("img").getAttribute("src")).toBe(
      "https://media.example.com/mountain-1.jpg"
    );
    expect(within(dialog).getByText(/From Example Travel/)).toBeTruthy();
    const source = within(dialog).getByRole("link", { name: /Visit source/ });
    expect(source.getAttribute("href")).toBe("https://www.example.com/mountains/1");
    expect(source.getAttribute("target")).toBe("_blank");

    fireEvent.click(within(dialog).getByRole("button", { name: "Next image" }));
    expect(within(dialog).getByRole("img").getAttribute("src")).toBe(
      "https://media.example.com/mountain-2.jpg"
    );

    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("falls back to the thumbnail when the source site blocks the original", () => {
    render(<ImageGallery result={gallery()} />);
    fireEvent.click(screen.getByRole("button", { name: "Open larger view: Mountain 1" }));
    const dialog = screen.getByRole("dialog");

    fireEvent.error(within(dialog).getByRole("img"));
    expect(within(dialog).getByRole("img").getAttribute("src")).toBe(
      "https://encrypted-tbn0.gstatic.com/images?q=tbn:1"
    );
    expect(within(dialog).getByText(/preview size/)).toBeTruthy();

    fireEvent.error(within(dialog).getByRole("img"));
    expect(within(dialog).getByText(/couldn.t be loaded/)).toBeTruthy();
  });

  it("shows a placeholder for a broken thumbnail and offers a reload", () => {
    render(<ImageGallery result={gallery()} />);

    fireEvent.error(screen.getAllByRole("img")[0]);

    expect(screen.getByRole("img", { name: /Mountain 1 \(image unavailable\)/ })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Reload images/ })).toBeTruthy();
  });

  it("fetches fresh results when every image has stopped loading", async () => {
    render(<ImageGallery result={gallery()} />);

    for (const img of screen.getAllByRole("img")) fireEvent.error(img);
    fireEvent.click(screen.getByRole("button", { name: /Images unavailable/ }));

    await waitFor(() => expect(screen.getByAltText("Fresh mountain")).toBeTruthy());
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(String(fetchMock.mock.calls[0][0])).toContain("/api/images/search");
  });

  it("says so when the images are only the closest match", () => {
    render(<ImageGallery result={gallery({ closestMatch: true })} />);

    expect(screen.getByText(/Closest matches from/)).toBeTruthy();
  });

  it("explains an empty result instead of showing anything else", () => {
    render(<ImageGallery result={gallery({ status: "empty", images: [], query: "qwxz" })} />);

    expect(screen.getByText(/No matching images found for “qwxz”/)).toBeTruthy();
    expect(document.querySelectorAll("img")).toHaveLength(0);
  });

  it("shows an error in plain words and retries through the backend", async () => {
    render(
      <ImageGallery
        result={gallery({
          status: "error",
          images: [],
          error: { code: "IMAGE_SEARCH_TIMEOUT", message: "raw provider text" },
        })}
      />
    );

    expect(screen.getByRole("alert").textContent).toContain("took too long");
    expect(screen.queryByText(/raw provider text|IMAGE_SEARCH/)).toBeNull();

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /Retry/ }));
    });

    await waitFor(() => expect(screen.getByAltText("Fresh mountain")).toBeTruthy());
    const body = JSON.parse(String(fetchMock.mock.calls[0][1]!.body));
    expect(body).toEqual({ query: "mountains", page: 1 });
    // Never the provider directly: the key lives on the server.
    expect(String(fetchMock.mock.calls[0][0])).not.toContain("serper");
  });

  it("shows a restored gallery as stored, without searching again", () => {
    const old = gallery({ retrievedAt: new Date(NOW - 30 * 60 * 60 * 1000).toISOString() });
    render(<ImageGallery result={old} />);

    expect(screen.getAllByRole("img")).toHaveLength(3);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("ImageGallerySkeleton", () => {
  it("announces the search and shows placeholder tiles", () => {
    render(<ImageGallerySkeleton query="beaches" />);

    expect(screen.getByRole("status").textContent).toContain("beaches");
    expect(screen.getByTestId("image-skeleton").children).toHaveLength(4);
  });
});

describe("MessageBubble with images", () => {
  const base: Message = {
    id: "m1",
    serverId: "s1",
    role: "assistant",
    content: "",
    timestamp: new Date(NOW),
  };

  it("shows a skeleton while the search runs", () => {
    render(
      <MessageBubble
        index={0}
        message={{
          ...base,
          tools: [
            { id: "c1", name: "search_images", status: "running", args: { query: "dogs" }, data: null },
          ],
        }}
      />
    );

    expect(screen.getByTestId("image-skeleton")).toBeTruthy();
    expect(screen.getByText(/Finding photos of “dogs”/)).toBeTruthy();
  });

  it("renders a restored conversation's gallery above its answer", () => {
    render(
      <MessageBubble
        index={0}
        message={{ ...base, content: "Here are some photos of mountains.", images: [gallery()] }}
      />
    );

    const imgs = Array.from(document.querySelectorAll("img"));
    expect(imgs).toHaveLength(3);
    const text = screen.getByText("Here are some photos of mountains.");
    // The gallery comes first in the document, then the sentence introducing it.
    expect(imgs[0].compareDocumentPosition(text) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });
});
