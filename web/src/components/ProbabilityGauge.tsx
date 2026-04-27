import { motion } from "motion/react";
import { AnimatedNumber } from "./AnimatedNumber";
import type { RiskBandName } from "@/lib/types";

interface Props {
  probability: number; // 0..1
  band: RiskBandName;
  size?: number;
}

const BAND_VAR: Record<RiskBandName, string> = {
  low: "var(--color-risk-low)",
  moderate: "var(--color-risk-moderate)",
  high: "var(--color-risk-high)",
  very_high: "var(--color-risk-very_high)",
};

export function ProbabilityGauge({ probability, band, size = 220 }: Props) {
  const stroke = 18;
  const radius = (size - stroke) / 2;
  const circ = 2 * Math.PI * radius;
  const offset = circ * (1 - probability);
  const color = BAND_VAR[band];

  return (
    <div className="relative inline-flex items-center justify-center" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90">
        <defs>
          <linearGradient id={`grad-${band}`} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%"   stopColor={color} stopOpacity="0.55" />
            <stop offset="100%" stopColor={color} stopOpacity="1" />
          </linearGradient>
          <filter id="ring-glow">
            <feGaussianBlur stdDeviation="3.5" />
          </filter>
        </defs>

        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          stroke="var(--color-muted)"
          strokeWidth={stroke}
          fill="none"
        />

        <motion.circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          stroke={`url(#grad-${band})`}
          strokeWidth={stroke}
          strokeLinecap="round"
          fill="none"
          strokeDasharray={circ}
          initial={{ strokeDashoffset: circ }}
          animate={{ strokeDashoffset: offset }}
          transition={{ duration: 1.1, ease: [0.16, 1, 0.3, 1] }}
          filter="url(#ring-glow)"
          style={{ opacity: 0.45 }}
        />

        <motion.circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          stroke={`url(#grad-${band})`}
          strokeWidth={stroke}
          strokeLinecap="round"
          fill="none"
          strokeDasharray={circ}
          initial={{ strokeDashoffset: circ }}
          animate={{ strokeDashoffset: offset }}
          transition={{ duration: 1.1, ease: [0.16, 1, 0.3, 1] }}
        />
      </svg>

      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="display text-5xl tabular-nums" style={{ color }}>
          <AnimatedNumber value={probability * 100} decimals={1} suffix="%" />
        </span>
        <span className="mt-1 text-[10px] font-medium uppercase tracking-[0.2em] text-[var(--color-muted-foreground)]">
          predicted probability
        </span>
      </div>
    </div>
  );
}
