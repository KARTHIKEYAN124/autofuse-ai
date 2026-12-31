"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  Handle,
  MarkerType,
  MiniMap,
  Node,
  NodeProps,
  Position,
  ReactFlow,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";

type TensorResult = {
  id: string;
  operation: string;
  shape: number[];
  dtype: string;
  flops: number;
  output_bytes: number;
};

type GraphResult = {
  nodes: TensorResult[];
  edges: { id: string; source: string; target: string }[];
  topological_order: string[];
  total_flops: number;
  estimated_memory_bytes: number;
  optimized?: GraphResult;
  optimization?: {
    constant_folded: number;
    dead_nodes_eliminated: number;
    common_subexpressions_eliminated: number;
    fused_elementwise_nodes: number;
    intermediate_buffer_bytes_saved: number;
    buffer_reuse_assignments: number;
  };
  comparison?: {
    numerically_validated: boolean;
    speedup: number;
    unoptimized: { median_seconds: number };
    optimized: { median_seconds: number };
  };
};

type NodeData = TensorResult & { label: string };

const initialInputs = "a: 2, 3\nb: 2, 3\nbias: 2, 3";
const initialExpressions = "sum = add(a, bias)\nscaled = multiply(sum, bias)\nactivated = relu(scaled)\noutput = add(activated, bias)";
const apiUrl = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const operationLabels: Record<string, string> = {
  input: "Input tensor",
  matmul: "Matrix multiply",
  add: "Vector addition",
  multiply: "Elementwise multiply",
  relu: "ReLU activation",
  reduce_sum: "Sum reduction",
  reduce_mean: "Mean reduction",
  fused_elementwise: "Fused elementwise",
  constant: "Constant tensor",
  einsum: "Einstein summation",
};

function TensorNode({ data, selected }: NodeProps) {
  const tensor = data as unknown as NodeData;
  const isInput = tensor.operation === "input" || tensor.operation === "constant";
  const isFused = tensor.operation === "fused_elementwise";
  return (
    <div className={`tensor-node ${isInput ? "input-node" : ""} ${isFused ? "fused-node" : ""} ${selected ? "selected" : ""}`}>
      <Handle type="target" position={Position.Left} className="graph-handle" />
      <div className="node-topline">
        <span className={`operation-dot ${isInput ? "input-dot" : ""}`} />
        <span className="node-operation">{operationLabels[tensor.operation] ?? tensor.operation}</span>
        <span className="node-kind">{isFused ? "FUSED" : isInput ? "IN" : "OP"}</span>
      </div>
      <p className="node-name">{tensor.label}</p>
      <div className="node-footer">
        <span>{tensor.dtype}</span>
        <span>[{tensor.shape.join(", ")}]</span>
      </div>
      <Handle type="source" position={Position.Right} className="graph-handle" />
    </div>
  );
}

const nodeTypes = { tensor: TensorNode };

function layoutGraph(result: GraphResult) {
  const depths = new Map<string, number>();
  result.topological_order.forEach((id) => {
    const incoming = result.edges.filter((edge) => edge.target === id);
    depths.set(id, incoming.length ? Math.max(...incoming.map((edge) => (depths.get(edge.source) ?? 0) + 1)) : 0);
  });
  const rowCounts = new Map<number, number>();
  const nodes: Node[] = result.nodes.map((tensor) => {
    const depth = depths.get(tensor.id) ?? 0;
    const row = rowCounts.get(depth) ?? 0;
    rowCounts.set(depth, row + 1);
    return {
      id: tensor.id,
      type: "tensor",
      position: { x: depth * 270, y: row * 142 },
      data: { ...tensor, label: tensor.id },
    };
  });
  return {
    nodes,
    edges: result.edges.map((edge) => ({
      ...edge,
      type: "smoothstep",
      markerEnd: { type: MarkerType.ArrowClosed, color: "#475569", width: 16, height: 16 },
      style: { stroke: "#475569", strokeWidth: 1.5 },
    })),
  };
}

function formatBytes(bytes: number) {
  return bytes < 1024 ? `${bytes} B` : `${(bytes / 1024).toFixed(1)} KB`;
}

export default function GraphWorkspace() {
  const [inputs, setInputs] = useState(initialInputs);
  const [expressions, setExpressions] = useState(initialExpressions);
  const [result, setResult] = useState<GraphResult | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [backendStatus, setBackendStatus] = useState<"checking" | "online" | "offline">("checking");
  const [view, setView] = useState<"original" | "optimized">("original");

  useEffect(() => {
    const controller = new AbortController();
    fetch(`${apiUrl}/api/v1/health`, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error("Backend health check failed.");
        setBackendStatus("online");
      })
      .catch((reason: unknown) => {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        setBackendStatus("offline");
      });
    return () => controller.abort();
  }, []);

  const analyze = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const parsedInputs = inputs.split("\n").filter((line) => line.trim()).map((line) => {
        const [name, dimensions] = line.split(":");
        const shape = dimensions?.split(",").map((dimension) => Number(dimension.trim())) ?? [];
        if (!name?.trim() || !shape.length || shape.some((size) => !Number.isInteger(size) || size <= 0)) {
          throw new Error("Define each tensor as name: positive, dimensions (one per line).");
        }
        return { name: name.trim(), shape, dtype: "float32" };
      });
      const parsedExpressions = expressions.split("\n").map((line) => line.trim()).filter(Boolean);
      if (!parsedExpressions.length) throw new Error("Add at least one graph expression.");
      const response = await fetch(`${apiUrl}/api/v1/graphs/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ inputs: parsedInputs, expressions: parsedExpressions }),
      });
      const body = await response.json();
      if (!response.ok) {
        const detail = body.detail;
        throw new Error(typeof detail === "string" ? detail : detail?.[0]?.msg ?? "Graph analysis failed.");
      }
      setResult(body);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Graph analysis failed.");
    } finally {
      setLoading(false);
    }
  }, [expressions, inputs]);

  const graph = useMemo(() => {
    const selected = view === "optimized" ? result?.optimized : result;
    return selected ? layoutGraph(selected) : { nodes: [], edges: [] };
  }, [result, view]);

  return (
    <main className="workspace">
      <header className="topbar">
        <div className="brand-mark" aria-hidden="true"><span /><span /><span /></div>
        <div>
          <p className="brand">AutoFuse <span>AI</span></p>
          <p className="brand-subtitle">Computational graph workspace</p>
        </div>
        <span className={`phase-badge backend-${backendStatus}`} role="status"><span />API {backendStatus === "checking" ? "CHECKING" : backendStatus.toUpperCase()}</span>
      </header>

      <section className="workspace-heading">
        <div>
          <p className="eyebrow">BUILD. VALIDATE. UNDERSTAND.</p>
          <h1>Your computation,<br /><span>mapped clearly.</span></h1>
          <p className="heading-description">Optimize materialization and fusion. Compare original and optimized execution on small NumPy workloads.</p>
        </div>
        <div className="metric-grid">
          <div className="metric"><span>OPERATIONS</span><strong>{result ? result.nodes.filter((node) => node.operation !== "input").length : "—"}</strong><small>validated nodes</small></div>
          <div className="metric"><span>MEASURED SPEEDUP</span><strong>{result?.comparison ? `${result.comparison.speedup.toFixed(2)}×` : "—"}</strong><small>small NumPy run</small></div>
          <div className="metric"><span>BUFFER REDUCTION</span><strong>{result?.optimization ? formatBytes(result.optimization.intermediate_buffer_bytes_saved) : "—"}</strong><small>estimated storage saved</small></div>
        </div>
      </section>

      <section className="workbench">
        <aside className="editor-panel">
          <div className="panel-heading"><span className="panel-number">01</span><h2>Define your graph</h2></div>
          <label htmlFor="tensors">INPUT TENSORS <span>NAME: SHAPE</span></label>
          <textarea id="tensors" className="code-input tensor-input" value={inputs} onChange={(event) => setInputs(event.target.value)} spellCheck={false} />
          <label htmlFor="expressions">EXPRESSIONS <span>RESTRICTED PYTHON</span></label>
          <textarea id="expressions" className="code-input expression-input" value={expressions} onChange={(event) => setExpressions(event.target.value)} spellCheck={false} />
          {error && <p className="error-message" role="alert">{error}</p>}
          <button className="analyze-button" onClick={() => void analyze()} disabled={loading}>
            <span>{loading ? "Optimizing graph…" : "Optimize & compare"}</span><span aria-hidden="true">→</span>
          </button>
          <div className="supported-operations">
            <p>SUPPORTED OPERATIONS</p>
            <div>{["matmul", "add", "multiply", "relu", "reduce_sum", "reduce_mean", "einsum"].map((operation) => <code key={operation}>{operation}</code>)}</div>
          </div>
          <p className="editor-note">Small CPU-only NumPy comparison. No GPU execution.</p>
        </aside>

        <div className="graph-panel">
          <div className="graph-heading">
            <div className="graph-view-tabs" role="tablist" aria-label="Graph version">
              <button className={view === "original" ? "active" : ""} onClick={() => setView("original")} role="tab" aria-selected={view === "original"}>Before optimization</button>
              <button className={view === "optimized" ? "active" : ""} onClick={() => setView("optimized")} role="tab" aria-selected={view === "optimized"} disabled={!result?.optimized}>After optimization</button>
            </div>
            <span className={`validation-status ${error ? "invalid" : ""}`}><span />{error ? "Check definition" : loading ? "Optimizing" : result?.comparison?.numerically_validated ? "NumPy verified" : result ? "DAG validated" : "Ready to analyze"}</span>
          </div>
          {result?.comparison && (
            <div className="comparison-strip">
              <span>ORIGINAL <strong>{(result.comparison.unoptimized.median_seconds * 1000).toFixed(3)} ms</strong></span>
              <span>OPTIMIZED <strong>{(result.comparison.optimized.median_seconds * 1000).toFixed(3)} ms</strong></span>
              <span>FOLDED <strong>{result.optimization?.constant_folded}</strong></span>
              <span>CSE <strong>{result.optimization?.common_subexpressions_eliminated}</strong></span>
              <span>FUSED <strong>{result.optimization?.fused_elementwise_nodes}</strong></span>
            </div>
          )}
          <div className="graph-canvas">
            {result && (view === "original" || result.optimized) ? (
              <ReactFlow key={view} nodes={graph.nodes} edges={graph.edges} nodeTypes={nodeTypes} fitView fitViewOptions={{ padding: 0.25 }} minZoom={0.25} maxZoom={1.5} nodesConnectable={false} deleteKeyCode={null}>
                <Background variant={BackgroundVariant.Dots} gap={22} size={1} color="#253149" />
                <Controls position="bottom-right" showInteractive={false} />
                <MiniMap pannable zoomable position="bottom-left" nodeColor="#1c2b42" maskColor="rgba(5, 10, 20, 0.75)" />
              </ReactFlow>
            ) : (
              <div className="empty-graph"><div className="empty-graph-icon">◇</div><h3>{loading ? "Building your graph" : "No graph to display"}</h3><p>{loading ? "Inferring shapes and validating dependencies…" : "Correct the definition and analyze again."}</p></div>
            )}
          </div>
          <div className="graph-legend"><span><i className="legend-input" />Input tensor</span><span><i className="legend-operation" />Operation</span><span className="legend-hint">Scroll to zoom · Drag to explore</span></div>
        </div>
      </section>
      <footer className="workspace-footer"><span>NETWORKX DAG ENGINE</span><span>Shape inference · Dependency validation · FLOP & memory estimation</span></footer>
    </main>
  );
}
