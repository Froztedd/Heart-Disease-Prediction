import { Bar, BarChart, Cell, LabelList, ResponsiveContainer, XAxis, YAxis } from "recharts";
import type { FeatureImpact } from "@/lib/types";

interface Props {
  impacts: FeatureImpact[];
  topN?: number;
}

export function SHAPWaterfall({ impacts, topN = 6 }: Props) {
  const data = [...impacts]
    .sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact))
    .slice(0, topN)
    .map((i) => ({
      feature: i.feature,
      impact: i.impact,
      value: i.value,
      label: `${i.feature}=${formatVal(i.value)}`,
    }))
    .reverse(); // recharts draws first item at top of horizontal bar

  return (
    <div className="h-[260px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ left: 8, right: 28, top: 8, bottom: 8 }}>
          <XAxis
            type="number"
            tick={{ fill: "var(--color-muted-foreground)", fontSize: 11 }}
            axisLine={false}
            tickLine={false}
          />
          <YAxis
            type="category"
            dataKey="label"
            width={120}
            tick={{ fill: "var(--color-foreground)", fontSize: 12 }}
            axisLine={false}
            tickLine={false}
          />
          <Bar dataKey="impact" radius={[4, 4, 4, 4]} barSize={18}>
            {data.map((d, idx) => (
              <Cell
                key={idx}
                fill={
                  d.impact > 0
                    ? "var(--color-risk-very_high)"
                    : "var(--color-risk-low)"
                }
              />
            ))}
            <LabelList
              dataKey="impact"
              position="right"
              formatter={((v: unknown) => {
                const n = typeof v === "number" ? v : Number(v);
                return n >= 0 ? `+${n.toFixed(3)}` : n.toFixed(3);
              }) as never}
              style={{ fill: "var(--color-muted-foreground)", fontSize: 11, fontVariantNumeric: "tabular-nums" }}
            />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function formatVal(v: number) {
  return Number.isInteger(v) ? v.toString() : v.toFixed(1);
}
