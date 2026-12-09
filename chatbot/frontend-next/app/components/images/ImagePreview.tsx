"use client";

import type { ImageResult } from "@/app/lib/images";
import { useFocusTrap } from "@/app/lib/useFocusTrap";
import { ChevronLeft, ChevronRight, ExternalLink, ImageOff, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { IconButton } from "../ui/Button";

interface ImagePreviewProps {
  images: ImageResult[];
  index: number;
  onIndexChange: (index: number) => void;
  onClose: () => void;
}

/**
 * A larger view of one gallery image, credited to the site it comes from.
 *
 * Shows the original file when its site allows hotlinking; many do not, so a
 * refused original falls back to Google's thumbnail before giving up.
 */
export default function ImagePreview({ images, index, onIndexChange, onClose }: ImagePreviewProps) {
  const panelRef = useRef<HTMLDivElement>(null);
  const image = images[index];
  const [view, setView] = useState<"full" | "thumbnail" | "broken">("full");
  const many = images.length > 1;

  useFocusTrap(panelRef, true, onClose);

  const step = useCallback(
    (delta: number) => {
      setView("full");
      onIndexChange((index + delta + images.length) % images.length);
    },
    [images.length, index, onIndexChange]
  );

  useEffect(() => {
    if (!many) return;
    function onKey(e: KeyboardEvent) {
      if (e.key === "ArrowLeft") step(-1);
      else if (e.key === "ArrowRight") step(1);
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [many, step]);

  if (!image) return null;

  return createPortal(
    <div className="fixed inset-0 z-90 flex items-center justify-center p-3 sm:p-6">
      <div className="animate-fade-in absolute inset-0 bg-scrim" onClick={onClose} aria-hidden />
      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="image-preview-title"
        className="animate-dialog-in relative flex max-h-full w-full max-w-4xl flex-col overflow-hidden rounded-3xl border border-line bg-overlay shadow-e3"
      >
        <div className="flex items-center gap-2 border-b border-line-subtle py-2 pl-4 pr-2">
          <h2 id="image-preview-title" className="min-w-0 flex-1 truncate text-small font-semibold text-fg">
            {image.title}
          </h2>
          {many && (
            <span className="shrink-0 text-micro tabular-nums text-fg-subtle" aria-live="polite">
              {index + 1} / {images.length}
            </span>
          )}
          <IconButton label="Close preview" onClick={onClose} data-autofocus>
            <X className="h-4.5 w-4.5" strokeWidth={1.9} aria-hidden />
          </IconButton>
        </div>

        <div className="relative flex min-h-0 flex-1 items-center justify-center bg-inset">
          {view === "broken" ? (
            <div className="flex h-64 flex-col items-center justify-center gap-2 text-fg-subtle">
              <ImageOff className="h-6 w-6" strokeWidth={1.75} aria-hidden />
              <span className="text-small">This image couldn&apos;t be loaded.</span>
            </div>
          ) : (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              key={`${image.id}-${view}`}
              src={view === "full" ? image.imageUrl : image.thumbnailUrl}
              alt={image.title}
              referrerPolicy="no-referrer"
              onError={() =>
                setView(
                  view === "full" && image.thumbnailUrl !== image.imageUrl ? "thumbnail" : "broken"
                )
              }
              className="max-h-[70dvh] w-auto max-w-full object-contain"
            />
          )}
          {many && (
            <>
              <IconButton
                label="Previous image"
                onClick={() => step(-1)}
                className="absolute left-2 top-1/2 -translate-y-1/2 bg-overlay/90 shadow-e2"
              >
                <ChevronLeft className="h-5 w-5" strokeWidth={1.9} aria-hidden />
              </IconButton>
              <IconButton
                label="Next image"
                onClick={() => step(1)}
                className="absolute right-2 top-1/2 -translate-y-1/2 bg-overlay/90 shadow-e2"
              >
                <ChevronRight className="h-5 w-5" strokeWidth={1.9} aria-hidden />
              </IconButton>
            </>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 px-4 py-3">
          <p className="min-w-0 flex-1 text-micro text-fg-subtle">
            {image.source ? `From ${image.source}` : "From the web"}
            {image.domain && image.domain !== image.source ? ` · ${image.domain}` : ""}
            {image.width && image.height ? ` · ${image.width} × ${image.height}` : ""}
            {view === "thumbnail" ? " · preview size (the site blocks direct display)" : ""}
          </p>
          <a
            href={image.sourceUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="tap-target inline-flex items-center gap-1.5 rounded-lg px-2 py-1 text-small font-medium text-accent-fg hover:bg-hover"
          >
            Visit source
            <ExternalLink className="h-3.5 w-3.5" strokeWidth={2} aria-hidden />
          </a>
        </div>
      </div>
    </div>,
    document.body
  );
}
