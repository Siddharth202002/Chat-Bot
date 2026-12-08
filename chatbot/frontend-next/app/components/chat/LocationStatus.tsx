"use client";

import { type LocationStatus as LocationPhase } from "@/app/lib/location";
import { cn } from "@/app/lib/utils";
import { Loader2, MapPinOff, X } from "lucide-react";
import { useState, type FormEvent } from "react";
import Button, { IconButton } from "../ui/Button";

interface LocationStatusProps {
  status: LocationPhase;
  message: string | null;
  onSubmitCity: (city: string) => void;
  onDismiss: () => void;
}

/** The extra line of guidance shown under a failure headline. */
const HINTS: Partial<Record<LocationPhase, string>> = {
  denied: "Enable location for this site in your browser settings, or type a city below.",
  unsupported: "Type a city below and it will be used instead.",
  // Names the real cause. Browsers allow geolocation only on HTTPS (localhost
  // excepted), which is why this works in development and not on a plain-http
  // deployment -- and why no browser setting can fix it.
  insecure:
    "Browsers only allow location on HTTPS, so the browser blocked it before we could ask. Type a city below instead.",
  error: "Try again, or type a city below.",
};

/**
 * A one-line strip that sits directly above the composer and explains what is
 * happening with the user's location. Deliberately quiet and never modal — the
 * composer stays usable in every state, including a hard denial.
 */
export default function LocationStatus({
  status,
  message,
  onSubmitCity,
  onDismiss,
}: LocationStatusProps) {
  const [city, setCity] = useState("");

  // A resolved location says nothing the user needs to act on, so it gets
  // no permanent strip above the composer. The attach menu shows the place
  // it resolved to, and offers stopping, on demand. What is left here is
  // only what is transient (a lookup in flight) or actionable (a failure,
  // which needs the city input).
  if (status === "ready") return null;

  // Idle renders nothing: the entry point is the composer's attach menu,
  // so a permanent strip above the input bar would just be clutter. This
  // component now only speaks up while something is happening or has
  // gone wrong.
  if (status === "idle") return null;

  const isFailure =
    status === "denied" ||
    status === "unsupported" ||
    status === "insecure" ||
    status === "error";
  const showForm = isFailure;
  const canSubmit = city.trim().length > 0;

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = city.trim();
    if (!trimmed) return;
    onSubmitCity(trimmed);
    setCity("");
  }

  const headline =
    status === "prompting"
      ? "Getting your location…"
      : status === "resolving"
        ? "Resolving your location…"
        : (message ??
            (status === "denied"
              ? "Location permission is required for this request."
              : status === "unsupported"
                ? "This browser does not support location."
                : status === "insecure"
                  ? "Location needs a secure (HTTPS) connection."
                  : "Could not work out where you are."));

  return (
    <div className="w-full shrink-0 px-3 sm:px-6 lg:px-10">
      <div
        className={cn(
          "mx-auto flex w-full max-w-3xl flex-col gap-1.5 pt-2",
          isFailure && "rounded-2xl border border-line-subtle bg-raised p-3 shadow-e1"
        )}
      >
        <div className="flex items-center gap-2">
          {status === "prompting" || status === "resolving" ? (
            <Loader2
              className="h-3.5 w-3.5 shrink-0 animate-spin text-fg-subtle"
              strokeWidth={2}
              aria-hidden
            />
          ) : (
            <MapPinOff className="h-3.5 w-3.5 shrink-0 text-fg-subtle" strokeWidth={1.75} aria-hidden />
          )}

          <p
            aria-live="polite"
            className={cn(
              "min-w-0 flex-1 truncate text-small",
              isFailure ? "text-fg-muted" : "text-fg-subtle"
            )}
          >
            {headline}
          </p>

          {isFailure && (
            <IconButton
              label="Dismiss location notice"
              size="sm"
              onClick={onDismiss}
              className="h-6 w-6 shrink-0"
            >
              <X className="h-3.5 w-3.5" strokeWidth={2} />
            </IconButton>
          )}
        </div>

        {isFailure && HINTS[status] && (
          <p className="pl-5.5 text-micro text-fg-subtle">{HINTS[status]}</p>
        )}

        {showForm && (
          <form onSubmit={handleSubmit} className="flex items-center gap-2 pl-5.5">
            <input
              type="text"
              value={city}
              onChange={(event) => setCity(event.target.value)}
              placeholder="City, e.g. Pune"
              aria-label="City to use for your location"
              autoComplete="address-level2"
              className={cn(
                "h-9 min-w-0 flex-1 rounded-full border border-line bg-raised px-3.5",
                "text-small text-fg placeholder:text-fg-subtle",
                "outline-none focus:border-focus sm:max-w-64"
              )}
            />
            <Button type="submit" size="sm" variant="secondary" disabled={!canSubmit}>
              Use city
            </Button>
          </form>
        )}
      </div>
    </div>
  );
}
