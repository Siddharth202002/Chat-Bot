"use client";

import { cn } from "@/app/lib/utils";
import { Code2, CloudSun, Globe, Lightbulb, PenLine, TrendingUp } from "lucide-react";
import { ICON_TILE } from "../tools/toolMeta";

// Each one runs through the normal send path; several exercise the real
// tools (live weather, web search, stock prices).
// `label` is what the chip shows; `text` is the question it sends.
const SUGGESTIONS: { icon: typeof Globe; label: string; text: string }[] = [
  { icon: CloudSun, label: "Today's weather", text: "What's the weather today?" },
  { icon: Globe, label: "Latest AI news", text: "What's the latest news in AI this week?" },
  { icon: Code2, label: "Python decorators", text: "Explain Python decorators" },
  { icon: Lightbulb, label: "A project idea", text: "Give me a project idea" },
  { icon: TrendingUp, label: "Apple stock price", text: "What's Apple's stock price?" },
  { icon: PenLine, label: "Write something creative", text: "Write something creative" },
];

/**
 * Starter prompts shown under the composer on an empty conversation. Each chip
 * sends its text straight through the normal send path.
 */
export default function SuggestionGrid({
  onSelect,
  disabled,
}: {
  onSelect: (text: string) => void;
  disabled?: boolean;
}) {
  return (
    <div className="shrink-0 px-4 pb-5 pt-3 sm:px-6 lg:px-8">
      {/* Chips size to their labels and wrap; the max width is what makes six
          of them settle into two rows of three (a 2 x 2 on phones). */}
      <ul className="mx-auto flex w-full max-w-160 flex-wrap justify-center gap-2.5 sm:gap-3">
        {SUGGESTIONS.map(({ icon: Icon, label, text }, i) => (
          // Phones get the first four; six stacked chips push the composer off-screen.
          <li key={text} className={cn(i >= 4 && "max-sm:hidden")}>
            <button
              type="button"
              disabled={disabled}
              onClick={() => onSelect(text)}
              title={text}
              style={{ animationDelay: `${120 + i * 35}ms` }}
              className={cn(
                "animate-rise group flex h-10 items-center gap-2.5 rounded-full",
                "border border-line-subtle bg-raised pl-1.5 pr-4 text-left shadow-e1",
                "text-small font-medium text-fg-muted",
                "transition-[color,box-shadow,transform] duration-150 ease-standard",
                "hover:-translate-y-px hover:border-line hover:text-fg hover:shadow-e2",
                "active:translate-y-0 disabled:pointer-events-none disabled:opacity-50"
              )}
            >
              <span
                className={cn(
                  "flex h-7 w-7 shrink-0 items-center justify-center rounded-full",
                  ICON_TILE
                )}
                aria-hidden
              >
                <Icon className="h-3.5 w-3.5" strokeWidth={2} />
              </span>
              <span className="whitespace-nowrap">{label}</span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
