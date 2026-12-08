import type { Metadata, Viewport } from "next";
import { JetBrains_Mono, Plus_Jakarta_Sans } from "next/font/google";
import { ToastProvider } from "./components/ui/Toast";
import { THEME_BOOTSTRAP, THEME_COLORS } from "./lib/theme";
import "./globals.css";

// Exposed as variables; globals.css maps them to --font-sans / --font-mono.
const jakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  variable: "--font-jakarta",
  display: "swap",
});

// Code blocks and inline code only.
const jetbrains = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Zeno AI",
  description:
    "Zeno AI — an assistant with real-time streaming answers, web search, live weather and PDF-grounded search.",
  // Declared explicitly so the brand mark wins over app/favicon.ico, which
  // Next would otherwise serve as the tab icon.
  icons: {
    icon: [{ url: "/brand/zeno-mark-network.svg", type: "image/svg+xml" }],
    apple: [{ url: "/brand/zeno-mark-network.svg" }],
  },
};

// No themeColor here: Next would tie it to the OS colour scheme. The
// <meta name="theme-color"> in <head> follows the in-app theme instead.
export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  // Keep the composer usable on iOS without zoom-on-focus surprises.
  maximumScale: 5,
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    // The bootstrap script may set data-theme before React hydrates.
    <html lang="en" className={`${jakarta.variable} ${jetbrains.variable}`} suppressHydrationWarning>
      <head>
        {/* Must come before the bootstrap script, which sets its colour. */}
        <meta name="theme-color" content={THEME_COLORS.light} />
        {/* Runs before first paint so neither a stored choice nor the OS
            setting flashes the wrong theme. */}
        <script dangerouslySetInnerHTML={{ __html: THEME_BOOTSTRAP }} />
      </head>
      <body className="font-sans antialiased">
        <ToastProvider>{children}</ToastProvider>
      </body>
    </html>
  );
}
