import { AnimatePresence, motion } from "motion/react";
import { AlertCircle, Sparkles } from "lucide-react";

import { Card, CardContent } from "@/components/ui/Card";
import { Skeleton } from "@/components/ui/Skeleton";
import type { FeatureMeta, PredictionResponse, RiskBandName } from "@/lib/types";
import { ProbabilityGauge } from "./ProbabilityGauge";
import { SHAPDrivers } from "./SHAPDrivers";
import { PercentileRail } from "./PercentileRail";

interface Props {
  result: PredictionResponse | undefined;
  features: FeatureMeta[];
  isPending: boolean;
  error: Error | null;
}

const BAND_TINT: Record<RiskBandName, string> = {
  low: "color-mix(in oklch, var(--color-risk-low) 11%, transparent)",
  moderate: "color-mix(in oklch, var(--color-risk-moderate) 12%, transparent)",
  high: "color-mix(in oklch, var(--color-risk-high) 14%, transparent)",
  very_high: "color-mix(in oklch, var(--color-risk-very_high) 16%, transparent)",
};
const BAND_VAR: Record<RiskBandName, string> = {
  low: "var(--color-risk-low)",
  moderate: "var(--color-risk-moderate)",
  high: "var(--color-risk-high)",
  very_high: "var(--color-risk-very_high)",
};

export function ResultsPanel({ result, features, isPending, error }: Props) {
  return (
    <div className="space-y-4">
      <AnimatePresence mode="wait">
        {error ? (
          <motion.div key="err" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <ErrorCard message={error.message} />
          </motion.div>
        ) : isPending ? (
          <motion.div key="loading" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <LoadingCard />
          </motion.div>
        ) : !result ? (
          <motion.div key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <EmptyCard />
          </motion.div>
        ) : (
          <motion.div
            key={`${result.probability}-${result.prediction}`}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
            className="space-y-4"
          >
            <Verdict result={result} />
            <DriversCard impacts={result.shap_values} features={features} />
            <PopulationCard data={result.population_comparison} />
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

function Verdict({ result }: { result: PredictionResponse }) {
  const band = result.risk_band.name;
  return (
    <Card
      className="relative overflow-hidden card-glow"
      style={{ background: BAND_TINT[band] }}
    >
      <div className="aurora aurora--soft" aria-hidden />
      <CardContent className="relative grid items-center gap-6 py-8 sm:grid-cols-[auto_1fr] sm:gap-8 sm:py-10">
        <div className="flex justify-center">
          <ProbabilityGauge probability={result.probability} band={band} />
        </div>

        <div className="space-y-3 text-center sm:text-left">
          <div
            className="inline-flex items-center rounded-full border px-3 py-1 text-[11px] font-medium uppercase tracking-[0.18em]"
            style={{
              borderColor: `color-mix(in oklch, ${BAND_VAR[band]} 50%, transparent)`,
              color: BAND_VAR[band],
              background: `color-mix(in oklch, ${BAND_VAR[band]} 12%, transparent)`,
            }}
          >
            {result.risk_band.label}
          </div>
          <h2 className="display text-3xl sm:text-4xl">
            {result.prediction === 1 ? (
              <>The model predicts <span className="italic">heart disease</span>.</>
            ) : (
              <>The model predicts <span className="italic">no heart disease</span>.</>
            )}
          </h2>
          <p className="text-sm leading-relaxed text-[var(--color-muted-foreground)] sm:text-base">
            {result.explanation}
          </p>
        </div>
      </CardContent>
    </Card>
  );
}

function DriversCard({
  impacts,
  features,
}: {
  impacts: PredictionResponse["shap_values"];
  features: FeatureMeta[];
}) {
  return (
    <Card className="card-glow">
      <CardContent className="space-y-4 py-6">
        <SectionHeading
          eyebrow="01 · Why"
          title="What pushed the probability"
          subtitle="Top six features by absolute SHAP impact. Red bars push toward disease, blue bars protect against it."
        />
        <SHAPDrivers impacts={impacts} features={features} />
      </CardContent>
    </Card>
  );
}

function PopulationCard({
  data,
}: {
  data: PredictionResponse["population_comparison"];
}) {
  return (
    <Card className="card-glow">
      <CardContent className="space-y-4 py-6">
        <SectionHeading
          eyebrow="02 · Compare"
          title="vs the healthy training cohort"
          subtitle="Each dot is this patient's percentile rank for the feature, against the healthy patients seen during training."
        />
        <PercentileRail data={data} />
      </CardContent>
    </Card>
  );
}

function SectionHeading({
  eyebrow,
  title,
  subtitle,
}: {
  eyebrow: string;
  title: string;
  subtitle: string;
}) {
  return (
    <div className="space-y-1.5">
      <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-[var(--color-muted-foreground)]">
        {eyebrow}
      </p>
      <h3 className="font-serif text-2xl tracking-tight">{title}</h3>
      <p className="text-sm text-[var(--color-muted-foreground)]">{subtitle}</p>
    </div>
  );
}

function ErrorCard({ message }: { message: string }) {
  return (
    <Card className="border-[var(--color-destructive)]/40">
      <CardContent className="py-6">
        <div className="flex items-start gap-3">
          <AlertCircle className="mt-0.5 h-5 w-5 text-[var(--color-destructive)]" />
          <div className="space-y-1">
            <h3 className="text-sm font-semibold text-[var(--color-destructive)]">
              Prediction failed
            </h3>
            <p className="text-sm text-[var(--color-muted-foreground)]">
              {message}. Confirm the API is running on{" "}
              <code className="rounded bg-[var(--color-muted)] px-1 py-0.5 text-xs">
                http://localhost:8000
              </code>
              .
            </p>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

function LoadingCard() {
  return (
    <Card>
      <CardContent className="space-y-4 py-8">
        <div className="flex items-center justify-center">
          <Skeleton className="h-[220px] w-[220px] rounded-full" />
        </div>
        <Skeleton className="h-6 w-3/4 mx-auto" />
        <div className="space-y-2">
          {[...Array(4)].map((_, i) => (
            <Skeleton key={i} className="h-12 w-full rounded-xl" />
          ))}
        </div>
      </CardContent>
    </Card>
  );
}

function EmptyCard() {
  return (
    <Card className="border-dashed">
      <CardContent className="space-y-3 py-12 text-center">
        <Sparkles className="mx-auto h-6 w-6 text-[var(--color-muted-foreground)]" />
        <h3 className="font-serif text-2xl">Run a prediction to begin.</h3>
        <p className="mx-auto max-w-md text-sm text-[var(--color-muted-foreground)]">
          Pick a sample patient or hand-edit the form. The model returns a
          probability, the top SHAP drivers, and how this patient compares to
          the healthy training cohort.
        </p>
      </CardContent>
    </Card>
  );
}
