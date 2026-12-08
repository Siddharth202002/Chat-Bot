/** Shared by the pre-paint bootstrap in layout.tsx and the useTheme hook. */
export const THEME_PREF_KEY = "zeno-chat:theme";

/** What the user picked. "system" follows the OS `prefers-color-scheme`. */
export type Theme = "light" | "dark" | "system";

/** The theme actually on screen. */
export type ResolvedTheme = "light" | "dark";

/**
 * Browser-chrome colour (`<meta name="theme-color">`) for each theme, kept in
 * step with the in-app theme rather than the OS setting.
 */
export const THEME_COLORS: Record<ResolvedTheme, string> = {
  light: "#f7f6f3", // = --color-canvas
  dark: "#1b1a18", // = dark --color-canvas
};

/**
 * Runs in <head> before first paint, so neither a stored choice nor the OS
 * setting ever flashes the wrong theme. Mirrors applyTheme in useTheme.ts.
 */
export const THEME_BOOTSTRAP = `try{var p=localStorage.getItem(${JSON.stringify(
  THEME_PREF_KEY
)});var d=p==="dark"||(p!=="light"&&matchMedia("(prefers-color-scheme: dark)").matches);if(d)document.documentElement.dataset.theme="dark";var m=document.querySelector('meta[name="theme-color"]');if(m)m.setAttribute("content",d?${JSON.stringify(
  THEME_COLORS.dark
)}:${JSON.stringify(THEME_COLORS.light)})}catch(e){}`;
