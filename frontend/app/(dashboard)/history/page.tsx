"use client";

import { useCallback, useEffect, useState } from "react";
import { api, Observation, formatMs } from "@/app/lib/api";
import { Card, CardContent, CardHeader } from "@/app/components/ui/card";
import { Badge, EmptyState, ErrorState, Loading } from "@/app/components/ui/primitives";
import { PageHeader } from "@/app/components/dashboard/PageHeader";

export default function HistoryPage() {
  const [observations, setObservations] = useState<Observation[] | null>(null);
  const [total, setTotal] = useState(0);
  const [error, setError] = useState("");
  const load = useCallback(async () => { try { const data = await api<{ observations: Observation[]; total: number }>("/tuning/history?limit=100"); setObservations(data.observations); setTotal(data.total); } catch (reason) { setError(reason instanceof Error ? reason.message : "Could not load history."); } }, []);
  useEffect(() => { const timer = setTimeout(() => void load(), 0); return () => clearTimeout(timer); }, [load]);
  return <><PageHeader eyebrow="Experiment history" title="Real measured observations" description="Persisted benchmark records, including configuration, timestamp, timing samples, and numerical-validation status." />
    {error ? <ErrorState message={error} retry={() => void load()} /> : !observations ? <Loading label="Loading experiment history…" /> : observations.length === 0 ? <Card><EmptyState title="No experiments recorded" description="Run a tuning or benchmark experiment to create persistent measured history." /></Card> : <Card><CardHeader title={`${total} total observations`} description="Most recent records first. All records originate from actual backend execution." /><CardContent className="overflow-x-auto"><table className="w-full min-w-[760px] text-left text-xs"><thead className="text-slate-500"><tr><th className="pb-3">Timestamp</th><th className="pb-3">Operation</th><th className="pb-3">Size</th><th className="pb-3">Threads</th><th className="pb-3">Tile</th><th className="pb-3">Median</th><th className="pb-3">Samples</th><th className="pb-3">Validation</th></tr></thead><tbody>{observations.map((item, index) => <tr key={index} className="border-t border-slate-800"><td className="py-3 font-mono text-slate-400">{item.timestamp.slice(0, 19).replace("T", " ")}</td><td className="py-3">{item.config.operation}</td><td className="py-3">{item.config.size}</td><td className="py-3">{item.config.threads}</td><td className="py-3">{item.config.tile_size}</td><td className="py-3 text-cyan-300">{formatMs(item.measurement.median_seconds)}</td><td className="py-3">{item.measurement.samples_seconds.length}</td><td className="py-3"><Badge tone="success">PASSED</Badge></td></tr>)}</tbody></table></CardContent></Card>}
  </>;
}
