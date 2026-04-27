import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/Card";
import type { MetadataResponse } from "@/lib/types";

interface Props {
  metadata?: MetadataResponse;
}

export function MethodologyPage({ metadata }: Props) {
  const m = metadata?.metrics;

  return (
    <div className="space-y-6">
      <section className="space-y-2">
        <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-[var(--color-muted-foreground)]">
          Methodology
        </p>
        <h1 className="display text-5xl">
          How the model <span className="italic">earned</span> its numbers.
        </h1>
        <p className="mt-3 max-w-3xl text-[var(--color-muted-foreground)]">
          What this project does, what it does not, and how the numbers in the
          footer were produced.
        </p>
      </section>

      <Card>
        <CardHeader>
          <CardTitle>Dataset</CardTitle>
          <CardDescription>UCI Cleveland Heart Disease, deduplicated.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-3 text-sm leading-relaxed">
          <p>
            The raw file shipped in this project is the well-known Kaggle 1025-row
            mirror. The underlying UCI Cleveland dataset has{" "}
            <span className="font-mono">~302 unique patients</span>; the rest are
            verbatim duplicates. After a stratified 80/20 split, 98.5% of test
            rows had an identical copy in train, which is what produced the
            original repo's 100% test accuracy. The pipeline here drops duplicates
            on load, so train and test never share a row.
          </p>
          <p>
            The raw file's <code>target</code> column is also clinically
            inverted: <code>target=1</code> patients are younger, have lower
            cholesterol, fewer diseased vessels, and less exercise-induced
            angina, contradicting every signal you would expect for a "disease"
            label. The data layer flips the target on load, so{" "}
            <code>target=1</code> means heart disease present everywhere
            downstream.
          </p>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Pipeline</CardTitle>
          <CardDescription>Leakage-free by construction.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-3 text-sm leading-relaxed">
          <p>
            Training wraps every candidate in{" "}
            <code>Pipeline(StandardScaler → clf)</code> and tunes
            hyperparameters with <code>GridSearchCV(cv=5, scoring='roc_auc')</code>.
            The scaler refits on each inner-CV training fold, so the held-out
            test set never participates in fitting any preprocessing step.
          </p>
          <p>
            Three candidates are compared: Logistic Regression, Random Forest,
            and SVM with RBF kernel. The held-out test set is touched exactly
            once, after model selection, to report the metrics shown below.
          </p>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Honest results</CardTitle>
          <CardDescription>
            Held-out test set, evaluated once after model selection.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {m ? (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <Metric label="Test accuracy"  value={m.test_accuracy} />
              <Metric label="Test precision" value={m.test_precision} />
              <Metric label="Test recall"    value={m.test_recall} />
              <Metric label="Test F1"        value={m.test_f1} />
              <Metric label="Test ROC-AUC"   value={m.test_roc_auc} />
              <Metric label="CV ROC-AUC"     value={m.cv_roc_auc_mean} stddev={m.cv_roc_auc_std} />
            </div>
          ) : (
            <p className="text-sm text-[var(--color-muted-foreground)]">
              Metrics will appear once /metadata loads.
            </p>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Limitations</CardTitle>
        </CardHeader>
        <CardContent>
          <ul className="ml-5 list-disc space-y-1.5 text-sm text-[var(--color-foreground)]">
            <li>Tiny dataset: 302 unique patients. Run-to-run variance is on the order of ±3% test accuracy.</li>
            <li>Single-center cohort (Cleveland Clinic, 1980s). Distribution shift to a modern population is severe.</li>
            <li>No external validation against an independent dataset.</li>
            <li>Educational portfolio project. Not a medical device, not for clinical decisions.</li>
          </ul>
        </CardContent>
      </Card>
    </div>
  );
}

function Metric({ label, value, stddev }: { label: string; value: number; stddev?: number }) {
  return (
    <div className="rounded-md border bg-[var(--color-muted)] p-3">
      <div className="text-xs text-[var(--color-muted-foreground)]">{label}</div>
      <div className="mt-1 font-mono text-lg">
        {value.toFixed(3)}
        {stddev != null && (
          <span className="ml-1 text-xs text-[var(--color-muted-foreground)]">
            ± {stddev.toFixed(3)}
          </span>
        )}
      </div>
    </div>
  );
}
