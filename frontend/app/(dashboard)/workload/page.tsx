"use client";

import dynamic from "next/dynamic";
import { useState } from "react";
import { api, Analysis } from "@/app/lib/api";
import { useWorkspace, Workload } from "@/app/components/dashboard/WorkspaceProvider";
import { Button } from "@/app/components/ui/button";
import { Card, CardContent, CardHeader } from "@/app/components/ui/card";
import { EmptyState, ErrorState, Input, Label } from "@/app/components/ui/primitives";
import { PageHeader } from "@/app/components/dashboard/PageHeader";

const Monaco = dynamic(() => import("@monaco-editor/react"), { ssr: false });

export default function WorkloadPage() {
  const { workload, setWorkload, analysis, setAnalysis } = useWorkspace();
  const [expressions, setExpressions] = useState(workload.expressions.join("\n"));
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const analyze = async () => {
    setLoading(true); setError("");
    try {
      const next: Workload = { ...workload, expressions: expressions.split("\n").map((line) => line.trim()).filter(Boolean) };
      const result = await api<Analysis>("/graphs/analyze", { method: "POST", body: JSON.stringify({ ...next, repetitions: 3 }) });
      setWorkload(next); setAnalysis(result);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Analysis failed."); }
    finally { setLoading(false); }
  };
  return <>
    <PageHeader eyebrow="Workload editor" title="Define an array program" description="Edit tensor shapes and restricted graph expressions, then analyze and execute the real backend pipeline." action={<Button onClick={() => void analyze()} disabled={loading}>{loading ? "Analyzing…" : "Analyze workload"}</Button>} />
    <div className="grid gap-5 xl:grid-cols-[0.75fr_1.25fr]"><Card><CardHeader title="Tensor inputs" description="Positive integer dimensions. float32 is used for measured execution." /><CardContent className="space-y-4">{workload.inputs.map((input, index) => <div key={index} className="grid grid-cols-[0.7fr_1.3fr] gap-3"><div><Label>Name</Label><Input value={input.name} onChange={(event) => { const inputs = [...workload.inputs]; inputs[index] = { ...input, name: event.target.value }; setWorkload({ ...workload, inputs }); }} /></div><div><Label>Dimensions (comma separated)</Label><Input value={input.shape.join(", ")} onChange={(event) => { const shape = event.target.value.split(",").map(Number).filter((value) => Number.isInteger(value) && value > 0); const inputs = [...workload.inputs]; inputs[index] = { ...input, shape }; setWorkload({ ...workload, inputs }); }} /></div></div>)}<Button variant="outline" size="sm" onClick={() => setWorkload({ ...workload, inputs: [...workload.inputs, { name: `tensor_${workload.inputs.length}`, shape: [16, 16], dtype: "float32" }] })}>Add tensor</Button></CardContent></Card><Card><CardHeader title="Graph expressions" description="Supported: matmul, add, multiply, relu, reduce_sum, reduce_mean, einsum." /><CardContent className="p-0"><Monaco height="420px" language="python" theme="vs-dark" value={expressions} onChange={(value) => setExpressions(value ?? "")} options={{ minimap: { enabled: false }, fontSize: 13, lineNumbers: "on", scrollBeyondLastLine: false, padding: { top: 20 } }} /></CardContent></Card></div>
    {error && <div className="mt-5"><ErrorState message={error} /></div>}
    {!analysis && !error && <div className="mt-5"><Card><EmptyState title="No analysis yet" description="Run the workload to populate the graph visualizer and before/after performance comparison." /></Card></div>}
  </>;
}
