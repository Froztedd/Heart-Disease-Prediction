import { HeartPulse } from "lucide-react";
import { Button } from "@/components/ui/Button";

interface Props {
  page: "predict" | "methodology";
  onNavigate: (p: "predict" | "methodology") => void;
}

export function Header({ page, onNavigate }: Props) {
  return (
    <header className="sticky top-0 z-30 border-b bg-[color-mix(in_oklch,var(--color-background)_82%,transparent)] backdrop-blur-xl">
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <button
          className="flex items-center gap-2.5 tracking-tight"
          onClick={() => onNavigate("predict")}
        >
          <span className="grid h-7 w-7 place-items-center rounded-md border bg-[color-mix(in_oklch,var(--color-primary)_10%,transparent)]">
            <HeartPulse className="h-3.5 w-3.5 text-[var(--color-primary)]" />
          </span>
          <span className="font-serif text-lg italic">heart.dx</span>
          <span className="hidden text-xs text-[var(--color-muted-foreground)] sm:inline">
            · risk explorer
          </span>
        </button>

        <nav className="flex items-center gap-1">
          <Button
            variant={page === "predict" ? "primary" : "ghost"}
            size="sm"
            onClick={() => onNavigate("predict")}
          >
            Predict
          </Button>
          <Button
            variant={page === "methodology" ? "primary" : "ghost"}
            size="sm"
            onClick={() => onNavigate("methodology")}
          >
            Methodology
          </Button>
          <a
            href="https://github.com/"
            target="_blank"
            rel="noopener noreferrer"
            className="ml-1 hidden sm:inline-flex"
            aria-label="GitHub"
          >
            <Button variant="ghost" size="sm">
              <svg viewBox="0 0 24 24" fill="currentColor" className="h-4 w-4" aria-hidden>
                <path d="M12 .5a12 12 0 0 0-3.79 23.4c.6.11.82-.26.82-.58v-2.05c-3.34.73-4.04-1.61-4.04-1.61-.55-1.39-1.34-1.76-1.34-1.76-1.09-.74.08-.73.08-.73 1.21.09 1.84 1.24 1.84 1.24 1.07 1.84 2.81 1.31 3.5 1 .11-.78.42-1.31.76-1.61-2.66-.3-5.47-1.33-5.47-5.93 0-1.31.47-2.38 1.24-3.22-.13-.3-.54-1.52.12-3.17 0 0 1.01-.32 3.3 1.23a11.49 11.49 0 0 1 6 0c2.29-1.55 3.29-1.23 3.29-1.23.66 1.65.25 2.87.12 3.17.78.84 1.24 1.91 1.24 3.22 0 4.61-2.81 5.62-5.49 5.92.43.37.81 1.1.81 2.22v3.29c0 .32.22.7.83.58A12 12 0 0 0 12 .5z"/>
              </svg>
            </Button>
          </a>
        </nav>
      </div>
    </header>
  );
}
