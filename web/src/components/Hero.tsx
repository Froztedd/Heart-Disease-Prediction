import { AlertTriangle } from "lucide-react";

export function Hero() {
  return (
    <section className="space-y-3">
      <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
        Honest heart-disease risk, with explanations.
      </h1>
      <p className="text-[var(--color-muted-foreground)] max-w-3xl">
        Random Forest classifier trained on the deduplicated UCI Cleveland
        dataset (n = 302). Held-out test ROC-AUC{" "}
        <span className="font-mono text-[var(--color-foreground)]">0.892</span>.
        Every prediction comes with per-feature SHAP impacts and a comparison
        against the healthy training cohort.
      </p>
      <div className="flex items-start gap-3 rounded-md border border-[var(--color-risk-very_high)]/40 bg-[color-mix(in_oklch,var(--color-risk-very_high)_8%,transparent)] p-3 text-sm">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--color-risk-very_high)]" />
        <p className="text-[var(--color-foreground)]">
          <span className="font-semibold">Educational demo only.</span> This is
          not a medical device and must not be used to make clinical decisions.
        </p>
      </div>
    </section>
  );
}
