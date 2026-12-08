# Zeno AI — web frontend

The chat interface for Zeno AI: a Next.js app that talks to the FastAPI backend in
`chatbot/api_server.py` and streams answers token by token over Server-Sent Events.

## Features

- Streaming answers with live markdown (GFM tables, task lists, syntax-highlighted code with copy)
- Edit a sent message or regenerate a reply; the conversation branches from that point
- Tool activity cards (web and news search, weather, stocks, location) while the assistant works
- PDF upload (button or drag-and-drop) and questions grounded in the document
- Chat history with search, delete and delete-all
- Model picker when the backend offers more than one model
- Light and dark themes, a collapsible sidebar, and a mobile drawer layout
- Keyboard shortcuts: `Ctrl/Cmd+K` focuses the composer, `Ctrl/Cmd+B` toggles the sidebar

## Stack

Next.js 16 (App Router) · React 19 · TypeScript · Tailwind CSS v4 · lucide-react ·
react-markdown + remark-gfm · react-syntax-highlighter (Prism) · Plus Jakarta Sans via `next/font`

## Running locally

1. Start the backend (from `chatbot/`, with its Python dependencies installed and
   `.env` filled in from the repository's `.env.example`):

   ```bash
   python api_server.py   # serves http://localhost:8000
   ```

2. Start the frontend (from this folder):

   ```bash
   npm install
   npm run dev            # http://localhost:3000
   ```

The frontend calls `http://localhost:8000` by default. To point it elsewhere, set
`NEXT_PUBLIC_API_URL` (for example in `.env.local`). The backend only accepts browser
requests from the origins in `CORS_ALLOW_ORIGINS` (default `http://localhost:3000`).

Scripts: `npm run dev`, `npm run build`, `npm run start`.

## Project layout

```
app/
  layout.tsx          Root layout: font, theme bootstrap (no flash of the wrong theme), toasts
  page.tsx            Auth screen, app state, SSE streaming, history, edit/retry branching
  globals.css         Design tokens (light + dark), glass utilities, markdown and animations
  components/
    chat/             ChatArea, MessageBubble, Composer, WelcomeHero, SuggestionGrid,
                      TypingIndicator, ModelPicker, LocationStatus
    layout/           Header, Sidebar, ProfileMenu, AnimatedWaveBackground
    tools/            Tool activity and weather cards
    ui/               Button, ConfirmDialog, Toast, Logo, Skeleton/Badge/EmptyState
  lib/                Streaming-markdown repair, theme, media query, focus trap, tool parsing
  hooks/              useUserLocation
public/brand/         Logo mark (also used as the favicon)
```

## Design tokens

All colours, radii, shadows and type sizes are defined once in `app/globals.css`
(`@theme` for light, `:root[data-theme="dark"]` for dark). Components use the semantic
names (`bg-raised`, `text-fg-muted`, `shadow-e2`, …) so both themes stay in step.
