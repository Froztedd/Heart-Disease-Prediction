import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";

import { api } from "@/lib/api";
import { PRESETS } from "@/lib/presets";
import type { PatientFeatures, PredictionResponse } from "@/lib/types";

import { Header } from "@/components/Header";
import { Hero } from "@/components/Hero";
import { Footer } from "@/components/Footer";
import { InputForm } from "@/components/InputForm";
import { ResultsPanel } from "@/components/ResultsPanel";
import { MethodologyPage } from "@/pages/MethodologyPage";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/Card";
import { Skeleton } from "@/components/ui/Skeleton";
import { AlertCircle } from "lucide-react";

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
    <div className="min-h-svh flex flex-col">
      <Header page={page} onNavigate={(p) => { setPage(p); predict.reset(); }} />

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6">
        {page === "predict" ? (
          <div className="space-y-8">
            <Hero />
            {metadata.isError && (
              <Card className="border-[var(--color-destructive)]/40">
                <CardHeader>
                  <CardTitle className="flex items-center gap-2 text-[var(--color-destructive)]">
                    <AlertCircle className="h-5 w-5" /> Could not reach the API
                  </CardTitle>
                </CardHeader>
                <CardContent className="text-sm">
                  {metadata.error.message}. Confirm{" "}
                  <code className="px-1 py-0.5 rounded bg-[var(--color-muted)]">
                    uvicorn api.main:app
                  </code>{" "}
                  is running on port 8000.
                </CardContent>
              </Card>
            )}

            {metadata.isPending ? (
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <Skeleton className="h-[640px] w-full" />
                <Skeleton className="h-[400px] w-full" />
              </div>
            ) : metadata.data ? (
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <InputForm
                  features={metadata.data.features}
                  defaultValues={PRESETS[0].features}
                  onSubmit={(v) => predict.mutate(v)}
                  isPending={predict.isPending}
                />
                <ResultsPanel
                  result={predict.data}
                  isPending={predict.isPending}
                  error={predict.error}
                />
              </div>
            ) : null}
          </div>
        ) : (
          <MethodologyPage metadata={metadata.data} />
        )}
      </main>

      <Footer metadata={metadata.data} />
    </div>
  );
}
