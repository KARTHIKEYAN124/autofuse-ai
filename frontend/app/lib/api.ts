export type GraphNode = { id: string; operation: string; shape: number[]; dtype: string; flops: number; output_bytes: number };
export type GraphData = { nodes: GraphNode[]; edges: { id: string; source: string; target: string }[]; topological_order: string[]; total_flops: number; estimated_memory_bytes: number };
export type Analysis = GraphData & {
  optimized?: GraphData;
  optimization?: Record<string, number>;
  comparison?: { speedup: number; numerically_validated: boolean; unoptimized: { median_seconds: number }; optimized: { median_seconds: number } };
};
export type Observation = { timestamp: string; config: Record<string, string | number | boolean>; measurement: { median_seconds: number; samples_seconds: number[]; numerically_validated: boolean } };
export type TuningStatus = { dataset: { observations: number; synthetic_samples: number }; model: { available: boolean; evaluation?: Record<string, number | string> }; hardware: Record<string, string | number> };
export type GPURuntime = { available: boolean; reason?: string };

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const session = typeof window !== "undefined" ? localStorage.getItem("autofuse-session") : null;
  const response = await fetch(`${API}/api/v1${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(session ? { "X-AutoFuse-Session": session } : {}), ...init?.headers },
    cache: "no-store",
  });
  const body = await response.json();
  if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : body.detail?.[0]?.msg ?? "Backend request failed.");
  return body as T;
}

export const formatMs = (seconds: number) => `${(seconds * 1000).toFixed(3)} ms`;
export const formatBytes = (bytes: number) => bytes < 1024 ? `${bytes} B` : `${(bytes / 1024).toFixed(1)} KB`;
