import { motion } from "motion/react";
import { ArrowDownRight, ArrowUpRight, TrendingUp } from "lucide-react";
import type { FeatureImpact, FeatureMeta } from "@/lib/types";

interface Props {
  impacts: FeatureImpact[];
  features: FeatureMeta[];
  topN?: number;
}

export function SHAPDrivers({ impacts, features, topN = 6 }: Props) {
  const featureMap = Object.fromEntries(features.map((f) => [f.name, f]));
  const sorted = [...impacts].sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
  const top = sorted.slice(0, topN);
  const max = Math.max(0.001, ...top.map((i) => Math.abs(i.impact)));

  return (
    <div className="space-y-2.5">
      {top.map((impact, idx) => {
        const meta = featureMap[impact.feature];
        const cats = meta?.categories;
        const valueLabel = cats?.[String(impact.value)] ?? formatVal(impact.value);
        const pct = (Math.abs(impact.impact) / max) * 100;
        const isRisk = impact.impact > 0;
        const color = isRisk ? "var(--color-risk-very_high)" : "var(--color-risk-low)";
        const isTop = idx === 0;

        return (
          <motion.div
            key={impact.feature}
            initial={{ opacity: 0, x: -8 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.45, delay: idx * 0.07, ease: [0.22, 1, 0.36, 1] }}
            className="group relative rounded-xl border bg-[var(--color-card)] p-3 hover:border-[color-mix(in_oklch,var(--color-foreground)_14%,transparent)]"
          >
            <div className="flex items-baseline justify-between gap-3">
              <div className="flex items-center gap-2">
                <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--color-muted-foreground)]">
                  {String(idx + 1).padStart(2, "0")}
                </span>
                <span className="text-sm font-medium tabular-nums">
                  {impact.feature}
                </span>
                <span className="text-xs text-[var(--color-muted-foreground)]">
                  = <span className="text-[var(--color-foreground)]">{valueLabel}</span>
                </span>
                {isTop && (
                  <span className="ml-1 inline-flex items-center gap-1 rounded-full border border-[color-mix(in_oklch,var(--color-primary)_40%,transparent)] bg-[color-mix(in_oklch,var(--color-primary)_8%,transparent)] px-2 py-0.5 text-[10px] font-medium text-[var(--color-primary)]">
                    <TrendingUp className="h-3 w-3" /> most influential
                  </span>
                )}
              </div>
              <div className="flex items-center gap-1.5 font-mono text-xs tabular-nums" style={{ color }}>
                {isRisk ? (
                  <ArrowUpRight className="h-3.5 w-3.5" />
                ) : (
                  <ArrowDownRight className="h-3.5 w-3.5" />
                )}
                {(impact.impact >= 0 ? "+" : "") + impact.impact.toFixed(3)}
              </div>
            </div>

            <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-[var(--color-muted)]">
              <motion.div
                className="h-full rounded-full"
                style={{ background: `linear-gradient(90deg, ${color}55, ${color})` }}
                initial={{ width: 0 }}
                animate={{ width: `${pct}%` }}
                transition={{ duration: 0.7, delay: idx * 0.07, ease: [0.16, 1, 0.3, 1] }}
              />
            </div>
            <div className="mt-1 text-[10px] text-[var(--color-muted-foreground)]">
              {isRisk ? "pushes probability up" : "pulls probability down"}
            </div>
          </motion.div>
        );
      })}
    </div>
  );
}

function formatVal(v: number) {
  return Number.isInteger(v) ? v.toString() : v.toFixed(1);
}
