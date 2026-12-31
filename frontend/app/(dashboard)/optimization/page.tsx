"use client";

import dynamic from "next/dynamic";
import { useState } from "react";
import { api, formatMs, Observation, TuningStatus } from "@/app/lib/api";
import { Card, CardContent, CardHeader } from "@/app/components/ui/card";
import { Badge, EmptyState, ErrorState, Input, Label, Select } from "@/app/components/ui/primitives";
import { Button } from "@/app/components/ui/button";
import { PageHeader } from "@/app/components/dashboard/PageHeader";

const ReactECharts = dynamic(() => import("echarts-for-react"), { ssr: false });
const strategies = ["static", "random", "bayesian", "ml_guided"];

export default function OptimizationPage() {
  const [strategy, setStrategy] = useState("bayesian");
  const [size, setSize] = useState(65536);
  const [budget, setBudget] = useState(4);
  const [result, setResult] = useState<{ best_verified: Observation; candidates: Observation[] } | null>(null);
  const [status, setStatus] = useState<TuningStatus | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const tune = async () => {
    setLoading(true); setError("");
    try {
      const tuned = await api<typeof result>(`/tuning/tune/${strategy}`, { method: "POST", body: JSON.stringify({ operation: "add", size, budget, top_k: 2, max_threads: 4, repetitions: 3 }) });
      setResult(tuned); setStatus(await api<TuningStatus>("/tuning/status"));
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Tuning failed."); }
    finally { setLoading(false); }
  };
  return <>
    <PageHeader eyebrow="AI optimization center" title="Measured configuration search" description="Compare real OpenMP thread configurations. Model predictions rank candidates, but measured execution always selects the winner." />
    <div className="grid gap-5 xl:grid-cols-[0.65fr_1.35fr]"><Card><CardHeader title="Search configuration" description="Small budget and workload for controlled development." /><CardContent className="space-y-4"><div><Label>Strategy</Label><Select value={strategy} onChange={(event) => setStrategy(event.target.value)}>{strategies.map((item) => <option key={item} value={item}>{item}</option>)}</Select></div><div><Label>Elements · Free 65,536 / Pro 1,000,000</Label><Input type="number" min={1} max={1000000} value={size} onChange={(event) => setSize(Number(event.target.value))} /></div><div><Label>Evaluation budget</Label><Input type="number" min={1} max={4} value={budget} onChange={(event) => setBudget(Number(event.target.value))} /></div><Button className="w-full" onClick={() => void tune()} disabled={loading}>{loading ? "Benchmarking candidates…" : "Run tuning"}</Button>{strategy === "ml_guided" && <p className="text-xs leading-5 text-amber-300">ML-guided search requires a previously trained XGBoost model.</p>}{error && <ErrorState message={error} />}</CardContent></Card><Card><CardHeader title="Verified best configuration" description="Lowest median measured execution time among evaluated candidates." />{result ? <CardContent><div className="grid gap-4 sm:grid-cols-3"><Metric label="Threads" value={String(result.best_verified.config.threads)} /><Metric label="Median time" value={formatMs(result.best_verified.measurement.median_seconds)} /><Metric label="Validated" value="NumPy passed" /></div><div className="mt-6 h-72"><ReactECharts option={{ backgroundColor: "transparent", tooltip: { trigger: "axis" }, xAxis: { type: "category", data: result.candidates.map((candidate) => `${candidate.config.threads} threads`), axisLabel: { color: "#94a3b8" } }, yAxis: { type: "value", name: "ms", axisLabel: { color: "#94a3b8" }, splitLine: { lineStyle: { color: "#1e293b" } } }, series: [{ type: "bar", data: result.candidates.map((candidate) => candidate.measurement.median_seconds * 1000), itemStyle: { color: "#22d3ee" } }] }} style={{ height: "100%" }} /></div></CardContent> : <EmptyState title="No tuning run" description="Choose a strategy and run a small measured search to see candidates and the verified best configuration." />}</Card></div>
    {status?.model.evaluation && <Card className="mt-5"><CardHeader title="Persisted model evaluation" description="Actual holdout metrics. Small initial models may be unreliable." /><CardContent className="flex flex-wrap gap-3">{Object.entries(status.model.evaluation).filter(([key]) => key !== "evaluation_split").map(([key, value]) => <Badge key={key} tone="neutral">{key}: {typeof value === "number" ? value.toFixed(4) : value}</Badge>)}</CardContent></Card>}
  </>;
}

function Metric({ label, value }: { label: string; value: string }) { return <div className="rounded-md border border-slate-800 p-4"><p className="font-mono text-[10px] text-slate-500">{label}</p><p className="mt-2 text-lg font-semibold text-cyan-300">{value}</p></div>; }
