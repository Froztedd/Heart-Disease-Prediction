import { motion } from "motion/react";
import type { PopulationComparison } from "@/lib/types";

interface Props {
  data: PopulationComparison[];
}

export function PercentileRail({ data }: Props) {
  const rows = [...data].sort((a, b) => Math.abs(b.percentile - 50) - Math.abs(a.percentile - 50));

  return (
    <div className="space-y-2">
      {/* axis ticks */}
      <div className="grid grid-cols-[88px_1fr_56px] gap-3 px-1 pb-2 text-[10px] font-mono uppercase tracking-wider text-[var(--color-muted-foreground)]">
        <span>feature</span>
        <div className="relative">
          <div className="absolute inset-x-0 top-1.5 flex justify-between">
            <span>0</span>
            <span>25</span>
            <span>50</span>
            <span>75</span>
            <span>100</span>
          </div>
        </div>
        <span className="text-right">value</span>
      </div>

      {rows.map((d, idx) => {
        const pct = Math.round(d.percentile);
        const tone =
          pct > 80 || pct < 20
            ? "var(--color-risk-high)"
            : pct > 65 || pct < 35
            ? "var(--color-risk-moderate)"
            : "var(--color-muted-foreground)";

        return (
          <motion.div
            key={d.feature}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.4, delay: idx * 0.04 }}
            className="grid grid-cols-[88px_1fr_56px] items-center gap-3"
          >
            <div className="text-xs">{d.feature}</div>

            <div className="relative h-6">
              {/* track */}
              <div className="absolute inset-y-[10px] inset-x-0 rounded-full bg-[var(--color-muted)]" />
              {/* tick guide */}
              {[25, 50, 75].map((t) => (
                <div
                  key={t}
                  className="absolute top-1 bottom-1 w-px bg-[var(--color-border)]"
                  style={{ left: `${t}%` }}
                />
              ))}
              {/* dot */}
              <motion.div
                initial={{ left: "0%", opacity: 0 }}
                animate={{ left: `${pct}%`, opacity: 1 }}
                transition={{ duration: 0.7, delay: 0.05 + idx * 0.04, ease: [0.16, 1, 0.3, 1] }}
                className="absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-[var(--color-card)]"
                style={{ background: tone, boxShadow: `0 0 12px ${tone}55` }}
              />
            </div>

            <div className="text-right font-mono text-xs tabular-nums" style={{ color: tone }}>
              {pct}<span className="text-[10px] text-[var(--color-muted-foreground)]">th</span>
            </div>
          </motion.div>
        );
      })}

      <p className="pt-2 text-xs text-[var(--color-muted-foreground)]">
        Percentile rank within the training set's healthy patients. Dots near
        the edges are unusual versus a healthy reference.
      </p>
    </div>
  );
}
