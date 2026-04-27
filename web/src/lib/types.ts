// TypeScript mirrors of api/schemas.py. Keep in sync.

export const FEATURE_ORDER = [
  "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
  "thalach", "exang", "oldpeak", "slope", "ca", "thal",
] as const;

export type FeatureName = (typeof FEATURE_ORDER)[number];

export type PatientFeatures = Record<FeatureName, number>;

export type RiskBandName = "low" | "moderate" | "high" | "very_high";

export interface RiskBand {
  name: RiskBandName;
  label: string;
}

export interface FeatureImpact {
  feature: FeatureName;
  value: number;
  impact: number;
}

export interface PopulationComparison {
  feature: FeatureName;
  value: number;
  percentile: number;
}

export interface PredictionResponse {
  prediction: 0 | 1;
  probability: number;
  risk_band: RiskBand;
  shap_values: FeatureImpact[];
  population_comparison: PopulationComparison[];
  explanation: string;
}

export interface FeatureMeta {
  name: FeatureName;
  description: string;
  valid_min: number;
  valid_max: number;
  type: "continuous" | "binary" | "categorical";
  categories: Record<string, string> | null;
}

export interface MetadataResponse {
  model_name: string;
  training_date_utc: string;
  feature_order: FeatureName[];
  features: FeatureMeta[];
  metrics: Record<string, number>;
  dataset: Record<string, string | number>;
  disclaimer: string;
}
