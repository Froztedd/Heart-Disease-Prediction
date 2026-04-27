import { Bar, BarChart, Cell, ResponsiveContainer, XAxis, YAxis, Tooltip } from "recharts";
import type { PopulationComparison } from "@/lib/types";

interface Props {
  data: PopulationComparison[];
}

export function PopulationComparisonChart({ data }: Props) {
  const rows = data
    .map((d) => ({
      feature: d.feature,
      percentile: Math.round(d.percentile),
      value: d.value,
    }))
    .sort((a, b) => b.percentile - a.percentile);

  return (
    <div className="h-[320px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ left: 8, right: 16, top: 8, bottom: 8 }}>
          <XAxis
            type="number"
            domain={[0, 100]}
            tickFormatter={(v) => `${v}%`}
            tick={{ fill: "var(--color-muted-foreground)", fontSize: 11 }}
            axisLine={false}
            tickLine={false}
          />
          <YAxis
            type="category"
            dataKey="feature"
            width={70}
            tick={{ fill: "var(--color-foreground)", fontSize: 11 }}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip
            cursor={{ fill: "var(--color-muted)" }}
            contentStyle={{
              background: "var(--color-card)",
              border: "1px solid var(--color-border)",
              borderRadius: 8,
              fontSize: 12,
            }}
            formatter={((v: unknown, _name: unknown, item: { payload?: { value?: number } }) => {
              const n = typeof v === "number" ? v : Number(v);
              const value = item?.payload?.value;
              return [`${n}th percentile (value=${value ?? "—"})`, "vs healthy"];
            }) as never}
          />
          <Bar dataKey="percentile" barSize={14} radius={[3, 3, 3, 3]}>
            {rows.map((r, idx) => (
              <Cell
                key={idx}
                fill={
                  r.percentile > 75
                    ? "var(--color-risk-high)"
                    : r.percentile < 25
                    ? "var(--color-risk-low)"
                    : "var(--color-muted-foreground)"
                }
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
