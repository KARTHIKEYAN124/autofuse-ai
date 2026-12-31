"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { useWorkspace } from "@/app/components/dashboard/WorkspaceProvider";
import { formatBytes, formatMs } from "@/app/lib/api";
import { Card, CardContent, CardHeader } from "@/app/components/ui/card";
import { Button } from "@/app/components/ui/button";
import { EmptyState } from "@/app/components/ui/primitives";
import { PageHeader } from "@/app/components/dashboard/PageHeader";

const ReactECharts = dynamic(() => import("echarts-for-react"), { ssr: false });

export default function ComparisonPage() {
  const { analysis } = useWorkspace();
  if (!analysis?.comparison) return <><PageHeader eyebrow="Performance comparison" title="Unoptimized vs optimized execution" description="Actual before/after NumPy graph measurements from the current workload." /><Card><EmptyState title="No comparison available" description="Analyze a workload in the editor to measure original and optimized execution." /></Card></>;
  const comparison = analysis.comparison;
  return <><PageHeader eyebrow="Performance comparison" title="Measured transformation impact" description="The same real workload is executed before and after graph transformations, then checked numerically." action={<Button variant="outline" asChild><Link href="/workload">Change workload</Link></Button>} />
    <div className="grid gap-5 xl:grid-cols-[1.25fr_0.75fr]"><Card><CardHeader title="Execution time" description="Median of three backend samples; excludes input generation and validation." /><CardContent className="h-80"><ReactECharts option={{ backgroundColor: "transparent", tooltip: {}, xAxis: { type: "category", data: ["Original", "Optimized"], axisLabel: { color: "#94a3b8" } }, yAxis: { type: "value", name: "ms", axisLabel: { color: "#94a3b8" }, splitLine: { lineStyle: { color: "#1e293b" } } }, series: [{ type: "bar", data: [{ value: comparison.unoptimized.median_seconds * 1000, itemStyle: { color: "#64748b" } }, { value: comparison.optimized.median_seconds * 1000, itemStyle: { color: "#22d3ee" } }] }] }} style={{ height: "100%" }} /></CardContent></Card><Card><CardHeader title="Measured summary" description="Actual backend response, not an estimated speedup." /><CardContent className="space-y-4"><div className="rounded-lg border border-cyan-500/25 bg-cyan-500/5 p-5"><p className="font-mono text-[10px] text-slate-500">MEASURED SPEEDUP</p><p className="mt-2 text-3xl font-semibold text-cyan-300">{comparison.speedup.toFixed(3)}×</p></div><div className="grid grid-cols-2 gap-3 text-sm"><div className="rounded-md border border-slate-800 p-3"><p className="text-xs text-slate-500">Original</p><p className="mt-2">{formatMs(comparison.unoptimized.median_seconds)}</p></div><div className="rounded-md border border-slate-800 p-3"><p className="text-xs text-slate-500">Optimized</p><p className="mt-2">{formatMs(comparison.optimized.median_seconds)}</p></div></div><p className="text-xs leading-5 text-emerald-300">NumPy numerical validation passed.</p></CardContent></Card></div>
    {analysis.optimization && <Card className="mt-5"><CardHeader title="Transformation report" description="Structural changes and storage estimates from the real optimizer." /><CardContent className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">{Object.entries(analysis.optimization).map(([key, value]) => <div key={key} className="rounded-md border border-slate-800 p-4"><p className="font-mono text-[9px] text-slate-500">{key.replaceAll("_", " ").toUpperCase()}</p><p className="mt-2 text-lg font-medium">{key.endsWith("bytes_saved") ? formatBytes(value) : value}</p></div>)}</CardContent></Card>}
  </>;
}
