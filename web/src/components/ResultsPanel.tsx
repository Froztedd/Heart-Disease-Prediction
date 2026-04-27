import { AlertCircle, Sparkles } from "lucide-react";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/Card";
import { Skeleton } from "@/components/ui/Skeleton";
import type { PredictionResponse, RiskBandName } from "@/lib/types";
import { ProbabilityGauge } from "./ProbabilityGauge";
import { SHAPWaterfall } from "./SHAPWaterfall";
import { PopulationComparisonChart } from "./PopulationComparisonChart";

interface Props {
  result: PredictionResponse | undefined;
  isPending: boolean;
  error: Error | null;
}

const BAND_BG: Record<RiskBandName, string> = {
  low:       "bg-[color-mix(in_oklch,var(--color-risk-low)_20%,transparent)] text-[var(--color-risk-low)]",
  moderate:  "bg-[color-mix(in_oklch,var(--color-risk-moderate)_22%,transparent)] text-[var(--color-risk-moderate)]",
  high:      "bg-[color-mix(in_oklch,var(--color-risk-high)_22%,transparent)] text-[var(--color-risk-high)]",
  very_high: "bg-[color-mix(in_oklch,var(--color-risk-very_high)_22%,transparent)] text-[var(--color-risk-very_high)]",
};

export function ResultsPanel({ result, isPending, error }: Props) {
  if (error) {
    return (
      <Card className="border-[var(--color-destructive)]/40">
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-[var(--color-destructive)]">
            <AlertCircle className="h-5 w-5" /> Prediction failed
          </CardTitle>
          <CardDescription>
            {error.message}. Confirm the API is running on{" "}
            <code className="px-1 py-0.5 rounded bg-[var(--color-muted)] text-xs">
              http://localhost:8000
            </code>
            .
          </CardDescription>
        </CardHeader>
      </Card>
    );
  }

  if (isPending) {
    return (
      <Card>
        <CardHeader>
          <Skeleton className="h-6 w-40" />
          <Skeleton className="h-4 w-72 mt-2" />
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex justify-center"><Skeleton className="h-[110px] w-[110px] rounded-full" /></div>
          <Skeleton className="h-[260px] w-full" />
          <Skeleton className="h-[320px] w-full" />
        </CardContent>
      </Card>
    );
  }

  if (!result) {
    return (
      <Card className="border-dashed">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Sparkles className="h-5 w-5 text-[var(--color-muted-foreground)]" />
            Awaiting input
          </CardTitle>
          <CardDescription>
            Submit the form to see the predicted risk, the top SHAP drivers,
            and how this patient compares to the healthy training cohort.
          </CardDescription>
        </CardHeader>
      </Card>
    );
  }

  const band = result.risk_band.name;

  return (
    <div className="space-y-4">
      <Card>
        <CardContent className="flex flex-col items-center gap-4 py-8 sm:flex-row sm:gap-8">
          <ProbabilityGauge probability={result.probability} band={band} />
          <div className="flex-1 space-y-2 text-center sm:text-left">
            <div className={`inline-flex items-center rounded-full px-3 py-1 text-xs font-semibold uppercase tracking-wide ${BAND_BG[band]}`}>
              {result.risk_band.label}
            </div>
            <h2 className="text-xl font-semibold">
              Predicted class: {result.prediction === 1 ? "Disease" : "No disease"}
            </h2>
            <p className="text-sm text-[var(--color-muted-foreground)]">
              {result.explanation}
            </p>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Why this prediction</CardTitle>
          <CardDescription>
            Top features by absolute SHAP impact on the disease class. Red bars push
            the probability up, blue bars push it down.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <SHAPWaterfall impacts={result.shap_values} />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>vs healthy cohort</CardTitle>
          <CardDescription>
            Percentile rank of each feature within the training set's healthy
            patients. Bars above 75% or below 25% are unusual relative to a
            healthy reference.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <PopulationComparisonChart data={result.population_comparison} />
        </CardContent>
      </Card>
    </div>
  );
}
