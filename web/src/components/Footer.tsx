import type { MetadataResponse } from "@/lib/types";

interface Props {
  metadata?: MetadataResponse;
}

export function Footer({ metadata }: Props) {
  const trained = metadata?.training_date_utc?.split("T")[0] ?? "—";
  const model = metadata?.model_name ?? "—";
  const auc = metadata?.metrics?.test_roc_auc?.toFixed(3) ?? "—";

  return (
    <footer className="mt-12 border-t">
      <div className="mx-auto flex max-w-6xl flex-col items-start gap-3 px-4 py-6 text-xs text-[var(--color-muted-foreground)] sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span>Model: <span className="font-mono text-[var(--color-foreground)]">{model}</span></span>
          <span>Trained: <span className="font-mono text-[var(--color-foreground)]">{trained}</span></span>
          <span>Test ROC-AUC: <span className="font-mono text-[var(--color-foreground)]">{auc}</span></span>
          <span>Dataset: UCI Cleveland (n=302, deduplicated)</span>
        </div>
        <div>MIT License · Educational portfolio project</div>
      </div>
    </footer>
  );
}
