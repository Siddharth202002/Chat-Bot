"use client";

import type { ImageResult } from "@/app/lib/images";
import { cn } from "@/app/lib/utils";
import { ImageOff } from "lucide-react";
import { useState } from "react";

interface ImageCardProps {
  image: ImageResult;
  onOpen: () => void;
  /** Reported once, so the gallery can tell "one bad file" from "expired URLs". */
  onBroken: (id: string) => void;
}

/** One thumbnail: lazy-loaded, with a placeholder until it arrives. */
export default function ImageCard({ image, onOpen, onBroken }: ImageCardProps) {
  const [state, setState] = useState<"loading" | "loaded" | "broken">("loading");

  if (state === "broken") {
    return (
      <div
        className="flex aspect-4/3 w-full flex-col items-center justify-center gap-1.5 rounded-xl border border-line-subtle bg-inset text-fg-subtle"
        role="img"
        aria-label={`${image.title} (image unavailable)`}
      >
        <ImageOff className="h-5 w-5" strokeWidth={1.75} aria-hidden />
        <span className="text-micro">Image unavailable</span>
      </div>
    );
  }

  return (
    <figure className="min-w-0">
      <button
        type="button"
        onClick={onOpen}
        className={cn(
          "group/img relative block aspect-4/3 w-full overflow-hidden rounded-xl border border-line-subtle bg-inset",
          "transition-shadow duration-150 hover:shadow-e2"
        )}
        aria-label={`Open larger view: ${image.title}`}
      >
        {state === "loading" && <span className="skeleton absolute inset-0" aria-hidden />}
        {/* A plain <img> of Google's thumbnail: shown as-is, never proxied,
            optimised or stored by this app. */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={image.thumbnailUrl}
          alt={image.title}
          loading="lazy"
          decoding="async"
          referrerPolicy="no-referrer"
          width={image.width ?? undefined}
          height={image.height ?? undefined}
          onLoad={() => setState("loaded")}
          onError={() => {
            setState("broken");
            onBroken(image.id);
          }}
          className={cn(
            "h-full w-full object-cover transition-[opacity,transform] duration-300 ease-standard",
            "group-hover/img:scale-[1.02]",
            state === "loaded" ? "opacity-100" : "opacity-0"
          )}
        />
      </button>
      <figcaption className="mt-1 px-0.5 text-micro text-fg-subtle">
        <span className="block truncate" title={image.title}>
          {image.title}
        </span>
        {image.domain && <span className="block truncate opacity-80">{image.domain}</span>}
      </figcaption>
    </figure>
  );
}
