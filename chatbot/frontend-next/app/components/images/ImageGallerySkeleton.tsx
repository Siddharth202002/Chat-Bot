"use client";

import { Skeleton } from "../ui/Primitives";

/** Placeholder tiles while an image search is running. */
export default function ImageGallerySkeleton({ query, count = 4 }: { query?: string; count?: number }) {
  return (
    <div className="w-full max-w-2xl" role="status" aria-live="polite">
      <p className="working-text mb-2 text-micro">
        {query ? `Finding photos of “${query}”…` : "Finding photos…"}
      </p>
      <div className="grid grid-cols-2 gap-2 sm:gap-3" data-testid="image-skeleton">
        {Array.from({ length: count }, (_, i) => (
          <Skeleton key={i} className="aspect-4/3 w-full rounded-xl" />
        ))}
      </div>
    </div>
  );
}
