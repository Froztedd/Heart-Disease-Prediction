import type { PatientFeatures } from "./types";

export interface Preset {
  name: string;
  description: string;
  features: PatientFeatures;
}

// These three presets were validated against the live model so demos return
// predictably-different probabilities (~0.06, ~0.45, ~0.96 with the current RF).
export const PRESETS: Preset[] = [
  {
    name: "Low-risk",
    description: "35yo female, normal vitals, no exercise angina",
    features: {
      age: 35, sex: 0, cp: 2, trestbps: 110, chol: 180,
      fbs: 0, restecg: 1, thalach: 180, exang: 0,
      oldpeak: 0.0, slope: 2, ca: 0, thal: 2,
    },
  },
  {
    name: "Borderline",
    description: "55yo male, mildly elevated BP and cholesterol",
    features: {
      age: 55, sex: 1, cp: 1, trestbps: 140, chol: 240,
      fbs: 0, restecg: 0, thalach: 150, exang: 0,
      oldpeak: 1.0, slope: 1, ca: 0, thal: 2,
    },
  },
  {
    name: "High-risk",
    description: "65yo male, asymptomatic CP, exercise angina, multiple diseased vessels",
    features: {
      age: 65, sex: 1, cp: 0, trestbps: 160, chol: 320,
      fbs: 1, restecg: 0, thalach: 110, exang: 1,
      oldpeak: 4.0, slope: 1, ca: 3, thal: 3,
    },
  },
];
