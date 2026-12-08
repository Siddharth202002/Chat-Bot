"use client";

import Logo from "../ui/Logo";

/** The empty-conversation greeting. The mark is deliberately static. */
export default function WelcomeHero() {
  return (
    <div className="flex w-full max-w-xl flex-col items-center text-center">
      <div className="mb-7 sm:mb-8 [@media(max-height:760px)]:mb-4">
        <Logo size={56} className="[@media(max-height:760px)]:h-10! [@media(max-height:760px)]:w-10!" />
      </div>

      <h1
        className="animate-rise text-display-sm leading-tight tracking-tight text-fg sm:text-display"
        style={{ animationDelay: "40ms" }}
      >
        How can I help you today?
      </h1>
      <p
        className="animate-rise mt-3 max-w-md text-body-lg text-fg-muted [@media(max-height:620px)]:hidden"
        style={{ animationDelay: "80ms" }}
      >
        Ask a question, search the web, check live weather, write or debug code, or
        attach a PDF and ask about it.
      </p>
    </div>
  );
}
