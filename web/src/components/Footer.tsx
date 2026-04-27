import type { MetadataResponse } from "@/lib/types";

interface Props {
  metadata?: MetadataResponse;
}

export function Footer({ metadata }: Props) {
  const trained = metadata?.training_date_utc?.split("T")[0] ?? "—";
  const model = metadata?.model_name ?? "—";
  const auc = metadata?.metrics?.test_roc_auc?.toFixed(3) ?? "—";

  return (
    <footer className="border-t">
      <div className="mx-auto grid max-w-6xl gap-6 px-4 py-10 text-sm sm:grid-cols-[2fr_3fr] sm:px-6">
        <div className="space-y-2">
          <p className="font-serif text-2xl italic">heart.dx</p>
          <p className="max-w-sm text-xs text-[var(--color-muted-foreground)]">
            Educational portfolio project demonstrating leakage-free ML and
            explainable predictions on the UCI Cleveland heart disease dataset.
          </p>
        </div>

        <dl className="grid grid-cols-2 gap-x-6 gap-y-3 text-xs sm:grid-cols-4">
          <Stat k="Model"        v={model} />
          <Stat k="Trained"      v={trained} />
          <Stat k="Test ROC-AUC" v={auc} />
          <Stat k="Dataset"      v="UCI Cleveland · n=302" small />
        </dl>
      </div>

      <div className="border-t bg-[var(--color-muted)]/30">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-4 text-[10px] uppercase tracking-[0.2em] text-[var(--color-muted-foreground)] sm:px-6">
          <span>MIT license</span>
          <span>Not a medical device</span>
        </div>
      </div>
    </footer>
  );
}

function Stat({ k, v, small }: { k: string; v: string; small?: boolean }) {
  return (
    <div>
      <dt className="font-mono text-[10px] uppercase tracking-wider text-[var(--color-muted-foreground)]">
        {k}
      </dt>
      <dd className={`font-mono ${small ? "text-[11px]" : "text-sm"} text-[var(--color-foreground)]`}>
        {v}
      </dd>
    </div>
  );
}
