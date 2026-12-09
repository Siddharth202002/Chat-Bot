"use client";

import {
  fetchImageSearch,
  imageErrorText,
  type ImageSearchResult,
} from "@/app/lib/images";
import { ImageOff, RotateCcw } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import Button from "../ui/Button";
import ImageCard from "./ImageCard";
import ImageGallerySkeleton from "./ImageGallerySkeleton";
import ImagePreview from "./ImagePreview";

interface ImageGalleryProps {
  result: ImageSearchResult;
}

/**
 * One image search's results inside an assistant message.
 *
 * Owns its own refresh: Retry after an error, and "Reload images" when the
 * pictures stop loading (third-party images can move or disappear after the
 * search was stored). Both go through the backend, which caches searches.
 */
export default function ImageGallery({ result: initial }: ImageGalleryProps) {
  const [result, setResult] = useState(initial);
  const [refreshing, setRefreshing] = useState(false);
  const [preview, setPreview] = useState<number | null>(null);
  const [broken, setBroken] = useState<Set<string>>(() => new Set());
  const abortRef = useRef<AbortController | null>(null);

  // A new payload for the same gallery (a re-run turn) replaces local state.
  useEffect(() => {
    setResult(initial);
    setBroken(new Set());
  }, [initial]);

  const refresh = useCallback(async () => {
    const query = result.query;
    if (!query) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setRefreshing(true);
    try {
      const next = await fetchImageSearch(query, result.id, result.page, controller.signal);
      if (!controller.signal.aborted) {
        setResult(next);
        setBroken(new Set());
      }
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setResult((r) => ({
          ...r,
          status: "error",
          images: [],
          error: { code: "IMAGE_SEARCH_UNAVAILABLE", message: "" },
        }));
      }
    } finally {
      if (!controller.signal.aborted) setRefreshing(false);
    }
  }, [result.id, result.page, result.query]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const markBroken = useCallback((id: string) => {
    setBroken((prev) => (prev.has(id) ? prev : new Set(prev).add(id)));
  }, []);

  if (refreshing) {
    return <ImageGallerySkeleton query={result.query} />;
  }

  const sourceLink = (
    <a
      href={result.sourceUrl}
      target="_blank"
      rel="noopener noreferrer"
      className="underline decoration-line-strong underline-offset-2 hover:text-fg"
    >
      {result.sourceName}
    </a>
  );

  if (result.status === "error") {
    return (
      <div
        className="flex w-full max-w-md items-center gap-3 rounded-2xl border border-line-subtle bg-raised py-2.5 pl-3.5 pr-2.5 shadow-e1"
        role="alert"
      >
        <ImageOff className="h-4.5 w-4.5 shrink-0 text-fg-subtle" strokeWidth={1.9} aria-hidden />
        <p className="min-w-0 flex-1 text-small text-fg-muted">{imageErrorText(result)}</p>
        {result.query && result.error?.code !== "IMAGE_SEARCH_NOT_CONFIGURED" && (
          <Button variant="secondary" size="sm" onClick={() => void refresh()}>
            <RotateCcw className="h-3.5 w-3.5" strokeWidth={2} aria-hidden />
            Retry
          </Button>
        )}
      </div>
    );
  }

  if (result.status === "empty" || result.images.length === 0) {
    return (
      <p className="flex items-center gap-2 text-small text-fg-subtle" role="status">
        <ImageOff className="h-4 w-4 shrink-0" strokeWidth={1.9} aria-hidden />
        <span>
          No matching images found{result.query ? ` for “${result.query}”` : ""} on {sourceLink}.
        </span>
      </p>
    );
  }

  const images = result.images;
  // Every image failing at once is not bad luck: the stored links have gone.
  const allBroken = broken.size > 0 && broken.size >= images.length;

  return (
    <section className="w-full max-w-2xl" aria-label={`Images of ${result.query}`}>
      <ul className="grid grid-cols-2 gap-2 sm:gap-3" role="list">
        {images.map((image, i) => (
          <li key={image.id} className="min-w-0">
            <ImageCard image={image} onOpen={() => setPreview(i)} onBroken={markBroken} />
          </li>
        ))}
      </ul>

      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-micro text-fg-subtle">
        <span>
          {result.closestMatch ? "Closest matches from " : "Results from "}
          {sourceLink} · each image links to its source
        </span>
        {(allBroken || broken.size > 0) && (
          <button
            type="button"
            onClick={() => void refresh()}
            className="tap-target inline-flex items-center gap-1 rounded-md font-medium text-accent-fg hover:underline"
          >
            <RotateCcw className="h-3 w-3" strokeWidth={2} aria-hidden />
            {allBroken ? "Images unavailable. Reload" : "Reload images"}
          </button>
        )}
      </div>

      {preview !== null && (
        <ImagePreview
          images={images}
          index={preview}
          onIndexChange={setPreview}
          onClose={() => setPreview(null)}
        />
      )}
    </section>
  );
}
