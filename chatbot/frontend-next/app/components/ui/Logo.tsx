import { cn } from "@/app/lib/utils";

/*
 * Zeno AI brand marks, drawn inline so they follow the theme:
 *   Logo      — the "z" on a soft square tile (avatar, rail, welcome, login)
 *   Wordmark  — "zeno", set tight in Plus Jakarta Sans ExtraBold (sidebar)
 * Static copies live in public/brand/ (zeno-mark.svg, zeno-wordmark.svg) for
 * the favicon and anywhere outside React.
 *
 * Both are decorative: every placement sits beside the visible words "Zeno
 * AI" or a heading, or carries its own screen-reader text.
 */

const SQUIRCLE =
  "M32 0C55 0 64 9 64 32S55 64 32 64 0 55 0 32 9 0 32 0Z";
const Z_GROUP = "translate(8.96 8.96) scale(0.72)";
const Z_GLYPH = "translate(14.88 51) scale(0.7)";
const Z_PATH =
  "M48.1 0L1.1 0L1.1 -12L28 -41.6L2.4 -41.6L2.4 -54.6L48 -54.6L48 -42.6L21.9 -13L48.1 -13L48.1 0";

export default function Logo({
  size = 28,
  className,
}: {
  /** Rendered edge length in px. */
  size?: number;
  className?: string;
}) {
  return (
    <svg
      viewBox="0 0 64 64"
      width={size}
      height={size}
      aria-hidden
      focusable="false"
      className={cn("shrink-0 select-none", className)}
      style={{ width: size, height: size }}
    >
      <path d={SQUIRCLE} fill="var(--color-accent)" />
      <g transform={Z_GROUP} fill="var(--color-on-accent)">
        <path transform={Z_GLYPH} d={Z_PATH} />
      </g>
    </svg>
  );
}

const WORDMARK_VIEWBOX = "-0.9 42.2 224.4 61";
const WORDMARK_PATHS = [
  "M48.1 100L1.1 100L1.1 88L28 58.4L2.4 58.4L2.4 45.4L48 45.4L48 57.4L21.9 87L48.1 87L48.1 100",
  "M77.5 101.2L77.5 101.2Q68.8 101.2 62.4 97.35Q56 93.5 52.5 87Q49 80.5 49 72.6L49 72.6Q49 64.4 52.65 58Q56.3 51.6 62.5 47.9Q68.7 44.2 76.5 44.2L76.5 44.2Q83 44.2 88 46.25Q93 48.3 96.45 52Q99.9 55.7 101.7 60.55Q103.5 65.4 103.5 71.1L103.5 71.1Q103.5 72.7 103.35 74.25Q103.2 75.8 102.8 76.9L102.8 76.9L64.6 76.9Q64.8 79 65.6 80.8L65.6 80.8Q67.1 84.3 70.2 86.25Q73.3 88.2 77.7 88.2L77.7 88.2Q81.7 88.2 84.55 86.6Q87.4 85 89 82.2L89 82.2L101 87.9Q99.4 91.9 95.95 94.9Q92.5 97.9 87.8 99.55Q83.1 101.2 77.5 101.2M64.9 65.9L64.9 65.9L87.6 65.9Q87.5 64.6 87.1 63.4L87.1 63.4Q86 60.1 83.25 58.15Q80.5 56.2 76.5 56.2L76.5 56.2Q72.6 56.2 69.8 58.1Q67 60 65.6 63.7L65.6 63.7Q65.2 64.7 64.9 65.9",
  "M123.8 100L108.8 100L108.8 45.4L122.8 45.4L122.8 52Q124.7 48.5 128.2 46.5L128.2 46.5Q132.4 44.2 138.1 44.2L138.1 44.2Q144.3 44.2 148.95 46.8Q153.6 49.4 156.2 54.05Q158.8 58.7 158.8 64.9L158.8 64.9L158.8 100L143.8 100L143.8 68.1Q143.8 64.9 142.55 62.6Q141.3 60.3 139.05 59Q136.8 57.7 133.8 57.7L133.8 57.7Q130.9 57.7 128.6 59Q126.3 60.3 125.05 62.6Q123.8 64.9 123.8 68.1L123.8 68.1L123.8 100",
  "M192.3 101.2L192.3 101.2Q184.2 101.2 177.55 97.5Q170.9 93.8 166.95 87.35Q163 80.9 163 72.7L163 72.7Q163 64.4 166.95 58Q170.9 51.6 177.55 47.9Q184.2 44.2 192.3 44.2L192.3 44.2Q200.4 44.2 207 47.9Q213.6 51.6 217.55 58Q221.5 64.4 221.5 72.7L221.5 72.7Q221.5 80.9 217.55 87.35Q213.6 93.8 207 97.5Q200.4 101.2 192.3 101.2M192.3 87.7L192.3 87.7Q196.4 87.7 199.45 85.8Q202.5 83.9 204.25 80.5Q206 77.1 206 72.7L206 72.7Q206 68.3 204.25 64.95Q202.5 61.6 199.45 59.65Q196.4 57.7 192.3 57.7L192.3 57.7Q188.2 57.7 185.1 59.65Q182 61.6 180.25 64.95Q178.5 68.3 178.5 72.7L178.5 72.7Q178.5 77.1 180.25 80.5Q182 83.9 185.1 85.8Q188.2 87.7 192.3 87.7",
];

/** The "zeno" wordmark in the current text colour. Pass a height; width follows. */
export function Wordmark({ height = 20, className }: { height?: number; className?: string }) {
  const [, , w, h] = WORDMARK_VIEWBOX.split(" ").map(Number);
  return (
    <svg
      viewBox={WORDMARK_VIEWBOX}
      height={height}
      width={(height * w) / h}
      aria-hidden
      focusable="false"
      className={cn("shrink-0 select-none", className)}
      fill="currentColor"
    >
      {WORDMARK_PATHS.map((d) => (
        <path key={d.slice(0, 16)} d={d} />
      ))}
    </svg>
  );
}
