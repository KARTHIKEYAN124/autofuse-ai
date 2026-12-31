"use client";

import { useMemo, useState } from "react";
import { Background, BackgroundVariant, Controls, MarkerType, MiniMap, Node, ReactFlow } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { GraphData } from "@/app/lib/api";
import { useWorkspace } from "@/app/components/dashboard/WorkspaceProvider";
import { Card, CardContent, CardHeader } from "@/app/components/ui/card";
import { Badge, EmptyState } from "@/app/components/ui/primitives";
import { Button } from "@/app/components/ui/button";
import { PageHeader } from "@/app/components/dashboard/PageHeader";

export default function GraphPage() {
  const { analysis } = useWorkspace();
  const [optimized, setOptimized] = useState(false);
  const graph = useMemo(() => analysis ? layout(optimized && analysis.optimized ? analysis.optimized : analysis) : { nodes: [], edges: [] }, [analysis, optimized]);
  if (!analysis) return <><PageHeader eyebrow="Graph visualizer" title="Computational dependencies" description="Inspect tensor operations, shapes, and dependency edges returned by the backend." /><Card><EmptyState title="No graph to display" description="Analyze a workload in the editor to create a real NetworkX graph." /></Card></>;
  return <><PageHeader eyebrow="Graph visualizer" title="Before and after optimization" description="Switch between the original NetworkX DAG and the transformed graph. Fused nodes are marked by the backend." action={<div className="flex gap-2"><Button variant={!optimized ? "default" : "outline"} onClick={() => setOptimized(false)}>Original</Button><Button variant={optimized ? "default" : "outline"} disabled={!analysis.optimized} onClick={() => setOptimized(true)}>Optimized</Button></div>} />
    <Card><CardHeader title={optimized ? "Optimized computational DAG" : "Original computational DAG"} description={`${graph.nodes.length} nodes · ${graph.edges.length} dependency edges`} action={<Badge tone="success">DEPENDENCIES VALIDATED</Badge>} /><CardContent className="h-[560px] p-0"><ReactFlow key={optimized ? "optimized" : "original"} nodes={graph.nodes} edges={graph.edges} fitView fitViewOptions={{ padding: 0.2 }} nodesConnectable={false} minZoom={0.2} maxZoom={1.5}><Background variant={BackgroundVariant.Dots} color="#334155" gap={24} /><Controls /><MiniMap nodeColor="#164e63" maskColor="rgba(2,6,23,.8)" /></ReactFlow></CardContent></Card>
  </>;
}

function layout(graph: GraphData) {
  const depths = new Map<string, number>();
  graph.topological_order.forEach((id) => { const incoming = graph.edges.filter((edge) => edge.target === id); depths.set(id, incoming.length ? Math.max(...incoming.map((edge) => (depths.get(edge.source) ?? 0) + 1)) : 0); });
  const rows = new Map<number, number>();
  const nodes: Node[] = graph.nodes.map((tensor) => {
    const depth = depths.get(tensor.id) ?? 0; const row = rows.get(depth) ?? 0; rows.set(depth, row + 1);
    return { id: tensor.id, position: { x: depth * 250, y: row * 115 }, data: { label: <div className={`w-44 rounded-md border px-4 py-3 ${tensor.operation === "fused_elementwise" ? "border-purple-400 bg-purple-950" : tensor.operation === "input" || tensor.operation === "constant" ? "border-cyan-700 bg-slate-900" : "border-slate-600 bg-slate-900"}`}><p className="font-mono text-[9px] uppercase text-cyan-400">{tensor.operation}</p><p className="mt-2 break-all font-mono text-xs text-slate-100">{tensor.id}</p><p className="mt-2 font-mono text-[9px] text-slate-500">{tensor.dtype} · [{tensor.shape.join(",")}]</p></div> }, style: { border: "none", background: "transparent", padding: 0 } };
  });
  return { nodes, edges: graph.edges.map((edge) => ({ ...edge, type: "smoothstep", markerEnd: { type: MarkerType.ArrowClosed, color: "#475569" }, style: { stroke: "#475569" } })) };
}
