"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { Activity, ArrowRight, Cpu, Database, Network } from "lucide-react";
import { api, GPURuntime, TuningStatus } from "@/app/lib/api";
import { Card, CardContent, CardHeader } from "@/app/components/ui/card";
import { Badge, EmptyState, ErrorState, Loading } from "@/app/components/ui/primitives";
import { Button } from "@/app/components/ui/button";
import { PageHeader } from "@/app/components/dashboard/PageHeader";

type Hardware = { cuda: GPURuntime & { devices: { name: string; total_memory_bytes: number }[] }; triton: GPURuntime; cpu_fallback: boolean };

export default function OverviewPage() {
  const [status, setStatus] = useState<TuningStatus | null>(null);
  const [hardware, setHardware] = useState<Hardware | null>(null);
  const [error, setError] = useState("");
  const load = useCallback(async () => {
    setError("");
    try { const [tuning, gpu] = await Promise.all([api<TuningStatus>("/tuning/status"), api<Hardware>("/execution/gpu/capabilities")]); setStatus(tuning); setHardware(gpu); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Backend unavailable."); }
  }, []);
  useEffect(() => { const timer = setTimeout(() => void load(), 0); return () => clearTimeout(timer); }, [load]);
  if (error) return <ErrorState message={error} retry={() => void load()} />;
  if (!status || !hardware) return <Loading label="Reading hardware and experiment status…" />;
  return <>
    <PageHeader eyebrow="Research workbench" title="Optimization overview" description="Live hardware availability, real experiment counts, and direct access to the current graph and tuning workflows." />
    <div className="grid gap-4 md:grid-cols-3"><Card><CardContent className="flex items-center gap-4"><Cpu className="text-cyan-400" /><div><p className="text-xs text-slate-500">CPU WORKERS</p><p className="mt-1 text-2xl font-semibold">{status.hardware.logical_cpu_count}</p></div></CardContent></Card><Card><CardContent className="flex items-center gap-4"><Database className="text-cyan-400" /><div><p className="text-xs text-slate-500">MEASURED OBSERVATIONS</p><p className="mt-1 text-2xl font-semibold">{status.dataset.observations}</p></div></CardContent></Card><Card><CardContent className="flex items-center gap-4"><Activity className="text-cyan-400" /><div><p className="text-xs text-slate-500">XGBOOST MODEL</p><div className="mt-2"><Badge tone={status.model.available ? "success" : "warning"}>{status.model.available ? "PERSISTED" : "NOT TRAINED"}</Badge></div></div></CardContent></Card></div>
    <div className="mt-5 grid gap-5 xl:grid-cols-[1fr_0.8fr]"><Card><CardHeader title="Execution hardware" description="Detected at request time. Unavailable runtimes are never presented as measured GPU results." /><CardContent className="space-y-4"><div className="flex items-center justify-between rounded-md border border-slate-800 p-4"><span className="text-sm">CUDA / CuPy</span><Badge tone={hardware.cuda.available ? "success" : "warning"}>{hardware.cuda.available ? "AVAILABLE" : "PENDING"}</Badge></div><p className="text-xs leading-5 text-slate-500">{hardware.cuda.reason}</p><div className="flex items-center justify-between rounded-md border border-slate-800 p-4"><span className="text-sm">Triton / PyTorch</span><Badge tone={hardware.triton.available ? "success" : "warning"}>{hardware.triton.available ? "AVAILABLE" : "PENDING"}</Badge></div><p className="text-xs leading-5 text-slate-500">{hardware.triton.reason}</p><div className="rounded-md border border-cyan-500/20 bg-cyan-500/5 p-4 text-sm text-cyan-100">NumPy and OpenMP CPU execution are available for development.</div></CardContent></Card><Card><CardHeader title="Start a measured experiment" description="Build a graph, compare transformations, and select configurations using measured execution time." /><CardContent className="space-y-3">{[["/workload", "Define a computational workload", Network], ["/optimization", "Open AI optimization center", Activity], ["/history", "Inspect measured experiment history", Database]].map(([href, label, Icon]) => <Button key={href as string} variant="outline" className="w-full justify-between" asChild><Link href={href as string}><span className="flex items-center gap-2"><Icon size={15} />{label as string}</span><ArrowRight size={14} /></Link></Button>)}</CardContent></Card></div>
    {status.dataset.observations === 0 && <div className="mt-5"><Card><EmptyState title="No measured observations yet" description="Use the workload editor or collect configurations from the AI optimization center to begin a real dataset." /></Card></div>}
  </>;
}
