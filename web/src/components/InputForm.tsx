import { useEffect, useMemo } from "react";
import { useForm, type SubmitHandler } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { Activity, Loader2 } from "lucide-react";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { Input, Label } from "@/components/ui/Input";
import { Select } from "@/components/ui/Select";
import { Slider } from "@/components/ui/Slider";
import { PRESETS } from "@/lib/presets";
import { FEATURE_ORDER, type FeatureMeta, type PatientFeatures } from "@/lib/types";

interface Props {
  features: FeatureMeta[];
  defaultValues: PatientFeatures;
  onSubmit: (values: PatientFeatures) => void;
  isPending: boolean;
}

function buildSchema(features: FeatureMeta[]) {
  const shape: Record<string, z.ZodType<number, unknown>> = {};
  for (const f of features) {
    shape[f.name] = z.coerce
      .number()
      .min(f.valid_min, `${f.name} must be at least ${f.valid_min}`)
      .max(f.valid_max, `${f.name} must be at most ${f.valid_max}`);
  }
  return z.object(shape);
}

export function InputForm({ features, defaultValues, onSubmit, isPending }: Props) {
  const schema = useMemo(() => buildSchema(features), [features]);

  const { register, handleSubmit, watch, reset, formState: { errors } } = useForm<PatientFeatures>({
    resolver: zodResolver(schema as never),
    defaultValues,
    mode: "onChange",
  });

  useEffect(() => { reset(defaultValues); }, [defaultValues, reset]);

  const submit: SubmitHandler<PatientFeatures> = (data) => {
    const cleaned = Object.fromEntries(
      FEATURE_ORDER.map((k) => [k, Number(data[k])]),
    ) as PatientFeatures;
    onSubmit(cleaned);
  };

  const currentValues = watch();

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Activity className="h-5 w-5" />
          Patient features
        </CardTitle>
        <CardDescription>
          Enter clinical values, or load a sample patient. Educational demo only,
          not a clinical tool.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-5">
        <div className="flex flex-wrap gap-2">
          {PRESETS.map((p) => (
            <Button
              key={p.name}
              type="button"
              variant="outline"
              size="sm"
              onClick={() => reset(p.features)}
              title={p.description}
            >
              {p.name}
            </Button>
          ))}
        </div>

        <form onSubmit={handleSubmit(submit)} className="space-y-5">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            {features.map((f) => {
              const err = errors[f.name as keyof typeof errors];
              const value = currentValues[f.name];
              const hasCategories = f.type !== "continuous" && f.categories;

              return (
                <div key={f.name} className="space-y-1.5">
                  <div className="flex items-baseline justify-between gap-2">
                    <Label htmlFor={f.name} className="capitalize">
                      {f.name}
                    </Label>
                    <span className="text-xs text-[var(--color-muted-foreground)]">
                      {f.description}
                    </span>
                  </div>

                  {hasCategories ? (
                    <Select id={f.name} {...register(f.name)}>
                      {Object.entries(f.categories!).map(([k, label]) => (
                        <option key={k} value={k}>{label}</option>
                      ))}
                    </Select>
                  ) : f.name === "oldpeak" ? (
                    <Input
                      id={f.name}
                      type="number"
                      step="0.1"
                      min={f.valid_min}
                      max={f.valid_max}
                      {...register(f.name)}
                    />
                  ) : (
                    <Slider
                      id={f.name}
                      min={f.valid_min}
                      max={f.valid_max}
                      step={1}
                      valueLabel={String(value)}
                      {...register(f.name)}
                    />
                  )}

                  {err && (
                    <p className="text-xs text-[var(--color-destructive)]">
                      {String((err as { message?: string }).message ?? "Invalid")}
                    </p>
                  )}
                </div>
              );
            })}
          </div>

          <Button type="submit" disabled={isPending} className="w-full" size="lg">
            {isPending ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" /> Predicting…
              </>
            ) : (
              "Predict risk"
            )}
          </Button>
        </form>
      </CardContent>
    </Card>
  );
}

