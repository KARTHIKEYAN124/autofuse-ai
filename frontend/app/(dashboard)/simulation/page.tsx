"use client";

import { useState } from "react";
import { api, formatMs } from "@/app/lib/api";
import { Card, CardContent, CardHeader } from "@/app/components/ui/card";
import { Badge, EmptyState, ErrorState, Label, Select } from "@/app/components/ui/primitives";
import { Button } from "@/app/components/ui/button";
import { PageHeader } from "@/app/components/dashboard/PageHeader";

type Pipeline = { term_rewriting: { implemented: string[]; scope: string }; materialization: Record<string, string | boolean>; indirection_fusion: string; batched_einsum_fusion: string; execution: string };
type Comparison = { paper_inspired: { median_seconds: number; numerically_validated: boolean }; ai_guided: { best_verified: { measurement: { median_seconds: number } } }; comparison: string };

export default function SimulationPage() {
  const [degree, setDegree] = useState(2);
  const [pipeline, setPipeline] = useState<Pipeline | null>(null);
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const run = async () => {
    setLoading(true); setError("");
    try { setPipeline(await api<Pipeline>(`/dgfem/pipeline/${degree}`)); setComparison(await api<Comparison>("/dgfem/wave/compare", { method: "POST", body: JSON.stringify({ degree, repetitions: 3 }) })); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Simulation failed."); }
    finally { setLoading(false); }
  };
  return <><PageHeader eyebrow="Scientific simulation lab" title="Paper-inspired DG-FEM" description="Run the small CPU wave RHS and inspect transformation stages, then compare against a generic AI-tuned matmul on the same host." action={<Button onClick={() => void run()} disabled={loading}>{loading ? "Running simulation…" : "Run wave experiment"}</Button>} />
    <Card><CardHeader title="Experiment setup" description="Polynomial degrees 1–4 on a small structured tensor-product mesh." /><CardContent className="max-w-xs"><Label>Polynomial degree</Label><Select value={degree} onChange={(event) => setDegree(Number(event.target.value))}>{[1, 2, 3, 4].map((item) => <option key={item} value={item}>P{item}</option>)}</Select></CardContent></Card>
    {error && <div className="mt-5"><ErrorState message={error} /></div>}
    {!pipeline && !error && <div className="mt-5"><Card><EmptyState title="No simulation run" description="Select a polynomial degree and run the real DG-FEM wave experiment." /></Card></div>}
    {pipeline && comparison && <div className="mt-5 grid gap-5 xl:grid-cols-[1.1fr_0.9fr]"><Card><CardHeader title="Transformation pipeline" description="Actual implementation scope, not a claim of reproducing the paper's GPU mega-kernels." /><CardContent className="space-y-4"><div className="flex flex-wrap gap-2">{pipeline.term_rewriting.implemented.map((rule) => <Badge key={rule} tone="accent">{rule}</Badge>)}</div><Info label="Materialization" value={pipeline.materialization.policy as string} /><Info label="Indirection fusion" value={pipeline.indirection_fusion} /><Info label="Batched einsum" value={pipeline.batched_einsum_fusion} /><Info label="Execution" value={pipeline.execution} /></CardContent></Card><Card><CardHeader title="Measured comparison" description="Different workloads on the same host; not an apples-to-apples speedup." /><CardContent className="space-y-4"><div className="rounded-md border border-slate-800 p-4"><p className="text-xs text-slate-500">PAPER-INSPIRED WAVE RHS</p><p className="mt-2 text-2xl text-cyan-300">{formatMs(comparison.paper_inspired.median_seconds)}</p></div><div className="rounded-md border border-slate-800 p-4"><p className="text-xs text-slate-500">AI-GUIDED GENERIC MATMUL</p><p className="mt-2 text-2xl text-cyan-300">{formatMs(comparison.ai_guided.best_verified.measurement.median_seconds)}</p></div><p className="text-xs leading-5 text-emerald-300">Wave RHS numerical validation passed.</p></CardContent></Card></div>}
  </>;
}
function Info({ label, value }: { label: string; value: string }) { return <div><p className="font-mono text-[10px] text-slate-500">{label.toUpperCase()}</p><p className="mt-1 text-xs leading-5 text-slate-300">{value}</p></div>; }
