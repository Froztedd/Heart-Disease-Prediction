import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { AlertCircle } from "lucide-react";

import { api } from "@/lib/api";
import { PRESETS } from "@/lib/presets";
import type { PatientFeatures, PredictionResponse } from "@/lib/types";

import { Header } from "@/components/Header";
import { Hero } from "@/components/Hero";
import { Footer } from "@/components/Footer";
import { InputForm } from "@/components/InputForm";
import { ResultsPanel } from "@/components/ResultsPanel";
import { MotionReveal } from "@/components/MotionReveal";
import { Aurora } from "@/components/Aurora";
import { MethodologyPage } from "@/pages/MethodologyPage";
import { Card, CardContent } from "@/components/ui/Card";
import { Skeleton } from "@/components/ui/Skeleton";

type Page = "predict" | "methodology";

export default function App() {
  const [page, setPage] = useState<Page>("predict");

  const metadata = useQuery({
    queryKey: ["metadata"],
    queryFn: api.metadata,
    staleTime: 5 * 60 * 1000,
    retry: 1,
  });

  const predict = useMutation<PredictionResponse, Error, PatientFeatures>({
    mutationFn: api.predict,
  });

  return (
    <div className="relative min-h-svh">
      <Aurora />
      <div className="relative flex min-h-svh flex-col">
        <Header page={page} onNavigate={(p) => { setPage(p); predict.reset(); }} />

        <main className="mx-auto w-full max-w-6xl flex-1 px-4 pb-20 pt-8 sm:px-6">
          {page === "predict" ? (
            <div className="space-y-12">
              <Hero />

              {metadata.isError && (
                <MotionReveal>
                  <Card className="border-[var(--color-destructive)]/40">
                    <CardContent className="py-5 text-sm">
                      <div className="flex items-start gap-3">
                        <AlertCircle className="mt-0.5 h-5 w-5 text-[var(--color-destructive)]" />
                        <div>
                          <p className="font-medium text-[var(--color-destructive)]">
                            Could not reach the API
                          </p>
                          <p className="mt-1 text-[var(--color-muted-foreground)]">
                            {metadata.error.message}. Confirm{" "}
                            <code className="rounded bg-[var(--color-muted)] px-1 py-0.5 text-xs">
                              uvicorn api.main:app
                            </code>{" "}
                            is running on port 8000.
                          </p>
                        </div>
                      </div>
                    </CardContent>
                  </Card>
                </MotionReveal>
              )}

              {metadata.isPending ? (
                <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                  <Skeleton className="h-[640px] w-full rounded-2xl" />
                  <Skeleton className="h-[400px] w-full rounded-2xl" />
                </div>
              ) : metadata.data ? (
                <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
                  <MotionReveal>
                    <InputForm
                      features={metadata.data.features}
                      defaultValues={PRESETS[0].features}
                      onSubmit={(v) => predict.mutate(v)}
                      isPending={predict.isPending}
                    />
                  </MotionReveal>
                  <MotionReveal delay={0.05}>
                    <ResultsPanel
                      result={predict.data}
                      features={metadata.data.features}
                      isPending={predict.isPending}
                      error={predict.error}
                    />
                  </MotionReveal>
                </div>
              ) : null}
            </div>
          ) : (
            <MotionReveal>
              <MethodologyPage metadata={metadata.data} />
            </MotionReveal>
          )}
        </main>

        <Footer metadata={metadata.data} />
      </div>
    </div>
  );
}
