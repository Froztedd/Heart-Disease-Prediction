import { useEffect, useMemo } from "react";
import { useForm, type SubmitHandler } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { Loader2 } from "lucide-react";
import { motion } from "motion/react";

import { Card, CardContent } from "@/components/ui/Card";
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
    <Card className="card-glow sticky top-24">
      <CardContent className="space-y-5 py-6">
        <div className="space-y-1.5">
          <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-[var(--color-muted-foreground)]">
            Inputs · 13 clinical features
          </p>
          <h3 className="font-serif text-2xl tracking-tight">Patient profile</h3>
        </div>

        <div className="flex flex-wrap gap-2">
          <span className="self-center text-[10px] font-mono uppercase tracking-wider text-[var(--color-muted-foreground)]">
            Quick preset:
          </span>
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
            {features.map((f, idx) => {
              const err = errors[f.name as keyof typeof errors];
              const value = currentValues[f.name];
              const hasCategories = f.type !== "continuous" && f.categories;

              return (
                <motion.div
                  key={f.name}
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.35, delay: idx * 0.02 }}
                  className="space-y-1.5"
                >
                  <div className="flex items-baseline justify-between gap-2">
                    <Label htmlFor={f.name} className="capitalize">
                      {f.name}
                    </Label>
                    <span className="text-[10px] uppercase tracking-wider text-[var(--color-muted-foreground)]">
                      {f.description.split("(")[0].trim()}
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
                </motion.div>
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
