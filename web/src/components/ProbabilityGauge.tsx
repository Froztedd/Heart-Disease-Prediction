import type { RiskBandName } from "@/lib/types";

interface Props {
  probability: number; // 0..1
  band: RiskBandName;
}

const RING = 110;
const STROKE = 14;
const RADIUS = (RING - STROKE) / 2;
const CIRC = 2 * Math.PI * RADIUS;

const BAND_VAR: Record<RiskBandName, string> = {
  low: "var(--color-risk-low)",
  moderate: "var(--color-risk-moderate)",
  high: "var(--color-risk-high)",
  very_high: "var(--color-risk-very_high)",
};

export function ProbabilityGauge({ probability, band }: Props) {
  const offset = CIRC * (1 - probability);
  return (
    <div className="relative inline-flex items-center justify-center">
      <svg width={RING} height={RING} className="-rotate-90">
        <circle
          cx={RING / 2}
          cy={RING / 2}
          r={RADIUS}
          stroke="var(--color-muted)"
          strokeWidth={STROKE}
          fill="none"
        />
        <circle
          cx={RING / 2}
          cy={RING / 2}
          r={RADIUS}
          stroke={BAND_VAR[band]}
          strokeWidth={STROKE}
          strokeLinecap="round"
          fill="none"
          strokeDasharray={CIRC}
          strokeDashoffset={offset}
          style={{ transition: "stroke-dashoffset 600ms ease-out" }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="text-2xl font-semibold tabular-nums">
          {(probability * 100).toFixed(1)}%
        </span>
        <span className="text-[10px] uppercase tracking-wider text-[var(--color-muted-foreground)]">
          probability
        </span>
      </div>
    </div>
  );
}
