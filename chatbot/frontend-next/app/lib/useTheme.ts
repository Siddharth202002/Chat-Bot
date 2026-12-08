"use client";

import { useCallback, useEffect, useState } from "react";
import { THEME_COLORS, THEME_PREF_KEY, type ResolvedTheme, type Theme } from "./theme";

export type { Theme };

const DARK_QUERY = "(prefers-color-scheme: dark)";

function readStoredTheme(): Theme {
  try {
    const stored = window.localStorage.getItem(THEME_PREF_KEY);
    if (stored === "light" || stored === "dark") return stored;
  } catch {
    // Blocked storage: fall through to the default.
  }
  return "system";
}

function resolve(theme: Theme): ResolvedTheme {
  if (theme !== "system") return theme;
  return window.matchMedia(DARK_QUERY).matches ? "dark" : "light";
}

/** Applies a resolved theme to <html> and to the browser chrome colour. */
function applyTheme(resolved: ResolvedTheme) {
  const root = document.documentElement;
  if (resolved === "dark") root.dataset.theme = "dark";
  else delete root.dataset.theme;
  document
    .querySelector('meta[name="theme-color"]')
    ?.setAttribute("content", THEME_COLORS[resolved]);
}

/**
 * Light / dark / system preference, applied as `data-theme` on <html> so every
 * design token swaps at once. The layout's inline bootstrap applies it before
 * paint; this hook reads the choice back, follows OS changes while "system"
 * is selected, and handles later changes.
 */
export function useTheme() {
  // Null until the stored choice is read, so nothing is applied over what
  // the pre-paint bootstrap already set.
  const [theme, setThemeState] = useState<Theme | null>(null);

  useEffect(() => {
    setThemeState(readStoredTheme());
  }, []);

  // Re-apply whenever the choice changes, and track the OS while on "system".
  useEffect(() => {
    if (theme === null) return;
    applyTheme(resolve(theme));
    if (theme !== "system") return;
    const mql = window.matchMedia(DARK_QUERY);
    const onChange = () => applyTheme(resolve("system"));
    mql.addEventListener("change", onChange);
    return () => mql.removeEventListener("change", onChange);
  }, [theme]);

  const setTheme = useCallback((next: Theme) => {
    setThemeState(next);
    try {
      if (next === "system") window.localStorage.removeItem(THEME_PREF_KEY);
      else window.localStorage.setItem(THEME_PREF_KEY, next);
    } catch {
      // Blocked storage: the choice still applies for this session.
    }
  }, []);

  return { theme: theme ?? "system", setTheme };
}
