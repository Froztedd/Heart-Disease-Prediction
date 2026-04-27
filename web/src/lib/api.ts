import type { MetadataResponse, PatientFeatures, PredictionResponse } from "./types";

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined) ?? "http://localhost:8000";

async function http<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText);
    throw new Error(`${res.status} ${res.statusText}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => http<{ status: "ok" }>("/health"),
  metadata: () => http<MetadataResponse>("/metadata"),
  predict: (patient: PatientFeatures) =>
    http<PredictionResponse>("/predict", {
      method: "POST",
      body: JSON.stringify(patient),
    }),
};
