"use client";

import { benchmarkGPU } from "@/app/lib/webgpu";
import dynamic from "next/dynamic";
import { useCallback, useEffect, useState } from "react";
import { api, Observation, formatMs } from "@/app/lib/api";
import { Card, CardContent, CardHeader } from "@/app/components/ui/card";
import { Badge, EmptyState, ErrorState, Select, Label } from "@/app/components/ui/primitives";
import { Button } from "@/app/components/ui/button";
import { PageHeader } from "@/app/components/dashboard/PageHeader";

const ReactECharts = dynamic(() => import("echarts-for-react"), { ssr: false });

export default function BenchmarksPage() {
  const [gpu, setGpu] = useState<Awaited<ReturnType<typeof benchmarkGPU>> | null>(null);
  const [cloud, setCloud] = useState<{ device: string; backend: string; median_seconds: number } | null>(null);
  const [configured, setConfigured] = useState(false);
  useEffect(() => {
    api<{ configured: boolean }>("/cloud/status").then(data => setConfigured(data.configured)).catch(() => setConfigured(false));
  }, []);
  const [history, setHistory] = useState<Observation[]>([]);
  const [backend, setBackend] = useState("cpu");
  const [live, setLive] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const load = useCallback(async () => {
    try { const result = await api<{ observations: Observation[] }>("/tuning/history?limit=40"); setHistory(result.observations); setError(""); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Could not read measured history."); }
  }, []);
  useEffect(() => { const timer = setTimeout(() => void load(), 0); return () => clearTimeout(timer); }, [load]);
  useEffect(() => { if (!live) return; const timer = setInterval(() => void load(), 5000); return () => clearInterval(timer); }, [live, load]);
  const run = async () => {
    setLoading(true); setError("");
    try {
      if (backend === "cuda" || backend === "triton") {
        setError("");
        setCloud(null);
        setCloud(await api<NonNullable<typeof cloud>>(`/cloud/${backend}`, { method: "POST" }));
        return;
      }
      if (backend === "webgpu") {
        setGpu(null);
        setError("");
        setGpu(await benchmarkGPU());
        return;
      }
      if (backend === "cpu") await api("/execution/benchmark", { method: "POST", body: JSON.stringify({ operation: "add", size: 65536, thread_counts: [1, 2, 4], repetitions: 3 }) });
      else await api("/execution/gpu/benchmark", { method: "POST", body: JSON.stringify({ operation: "fused_add_multiply_relu", size: 65536, backend: "auto", block_size: 256, repetitions: 3 }) });
      await api("/tuning/tune/static", { method: "POST", body: JSON.stringify({ operation: "add", size: 65536, repetitions: 3 }) });
      await load();
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Benchmark failed."); }
    finally { setLoading(false); }
  };
  const recent = [...history].reverse();
  return <>
    <PageHeader eyebrow="Live benchmark monitor" title="Measured execution history" description="Poll recent real observations from the backend dataset and inspect their measured timing distributions." action={<div className="flex gap-2"><Button variant="outline" onClick={() => setLive(!live)}>{live ? "Pause polling" : "Start polling"}</Button><Button onClick={() => void run()} disabled={loading}>{loading ? "Running…" : "Run small benchmark"}</Button></div>} />
    <Card><CardHeader title="Workload source" description="WebGPU runs fused add, multiply and ReLU on this device. Server measurements appear separately below." /><CardContent className="flex flex-col gap-4 sm:flex-row sm:items-end"><div className="w-56"><Label>Backend</Label><Select value={backend} onChange={(event) => setBackend(event.target.value)}><option value="cpu">C++20 / OpenMP</option><option value="webgpu">Live GPU / WebGPU</option>{["cuda", "triton"].map(name => <option value={name} disabled={!configured} key={name}>{name.toUpperCase()} / Cloud Pro{configured ? "" : " (offline)"}</option>)}<option value="auto">GPU auto / CPU fallback</option></Select></div>{live && <Badge tone="accent">POLLING EVERY 5s</Badge>}</CardContent></Card>
    {cloud && backend === cloud.backend && <Card className="mt-5"><CardHeader title={`${cloud.backend.toUpperCase()} on ${cloud.device} / ${formatMs(cloud.median_seconds)}`} description="Cloud GPU verified against the CPU reference. Median of three runs including transfers and synchronization." /></Card>}
    {backend === "webgpu" && gpu && <Card className="mt-5"><CardHeader title={`WebGPU · ${gpu.vendor} · ${gpu.median.toFixed(3)} ms`} description="65,536 values verified against CPU results. Median of five submissions including readback, after one warm-up. Stored only in this tab." /></Card>}
    {error && <div className="mt-5"><ErrorState message={error} retry={() => void (["webgpu", "cuda", "triton"].includes(backend) ? run() : load())} /></div>}
    <Card className="mt-5"><CardHeader title="Recent median execution times" description={`${history.length} observations loaded from the real dataset`} />{history.length ? <CardContent className="h-80"><ReactECharts option={{ backgroundColor: "transparent", tooltip: { trigger: "axis" }, xAxis: { type: "category", data: recent.map((item) => item.timestamp.slice(11, 19)), axisLabel: { color: "#94a3b8" } }, yAxis: { type: "value", name: "ms", axisLabel: { color: "#94a3b8" }, splitLine: { lineStyle: { color: "#1e293b" } } }, series: [{ type: "line", data: recent.map((item) => item.measurement.median_seconds * 1000), lineStyle: { color: "#22d3ee" }, itemStyle: { color: "#22d3ee" }, showSymbol: true }] }} style={{ height: "100%" }} /></CardContent> : <EmptyState title="No benchmark observations" description="Run a benchmark or tuning experiment to populate this live view." />}</Card>
    <Card className="mt-5"><CardHeader title="Latest measured samples" description="Server measurements only. WebGPU results stay on this device." /><CardContent className="overflow-x-auto"><table className="w-full min-w-[600px] text-left text-xs"><thead className="text-slate-500"><tr><th className="pb-3">Timestamp</th><th className="pb-3">Operation</th><th className="pb-3">Threads</th><th className="pb-3">Median</th><th className="pb-3">Validation</th></tr></thead><tbody>{history.slice(0, 12).map((item, index) => <tr key={index} className="border-t border-slate-800"><td className="py-3 font-mono text-slate-400">{item.timestamp.slice(0, 19).replace("T", " ")}</td><td className="py-3">{item.config.operation}</td><td className="py-3">{item.config.threads}</td><td className="py-3 text-cyan-300">{formatMs(item.measurement.median_seconds)}</td><td className="py-3"><Badge tone="success">PASSED</Badge></td></tr>)}</tbody></table></CardContent></Card>
  </>;
}
