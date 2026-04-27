import { motion } from "motion/react";
import { Sparkles } from "lucide-react";

export function Hero() {
  return (
    <section className="relative isolate overflow-hidden rounded-[2rem] border bg-[var(--color-card)] px-6 py-16 sm:px-12 sm:py-20">
      <div className="aurora aurora--soft" aria-hidden />
      <div className="relative grain" />

      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
        className="relative max-w-3xl space-y-7"
      >
        <span className="inline-flex items-center gap-2 rounded-full border bg-[color-mix(in_oklch,var(--color-foreground)_4%,transparent)] px-3 py-1 text-xs font-medium tracking-wide">
          <Sparkles className="h-3.5 w-3.5 text-[var(--color-primary)]" />
          Random Forest, leakage-free pipeline
          <span className="font-mono text-[var(--color-muted-foreground)]">
            ROC-AUC 0.892
          </span>
        </span>

        <h1 className="display text-5xl sm:text-7xl">
          <span>Heart-disease risk,</span>{" "}
          <span className="italic text-[var(--color-primary)]">honestly explained.</span>
        </h1>

        <p className="max-w-2xl text-base text-[var(--color-muted-foreground)] sm:text-lg">
          Submit thirteen clinical features and watch the model show its work,
          one SHAP attribution at a time. Every prediction shows the drivers,
          the population context, and a plain-English summary.
        </p>

        <div className="flex flex-wrap items-center gap-3 text-xs text-[var(--color-muted-foreground)]">
          <Tag>UCI Cleveland · n = 302</Tag>
          <Tag>SHAP attributions per prediction</Tag>
          <Tag>Educational demo, not a medical device</Tag>
        </div>
      </motion.div>
    </section>
  );
}

function Tag({ children }: { children: React.ReactNode }) {
  return (
    <span className="rounded-full border px-3 py-1 font-mono text-[10px] uppercase tracking-[0.14em]">
      {children}
    </span>
  );
}
