"use client";

import { createContext, useContext, useState } from "react";
import type { Analysis } from "@/app/lib/api";

export type Workload = { inputs: { name: string; shape: number[]; dtype: string }[]; expressions: string[] };
type Store = { workload: Workload; setWorkload: (workload: Workload) => void; analysis: Analysis | null; setAnalysis: (analysis: Analysis | null) => void };
const WorkspaceContext = createContext<Store | null>(null);

export const defaultWorkload: Workload = {
  inputs: [{ name: "a", shape: [16, 16], dtype: "float32" }, { name: "b", shape: [16, 16], dtype: "float32" }, { name: "bias", shape: [16, 16], dtype: "float32" }],
  expressions: ["sum = add(a, b)", "scaled = multiply(sum, bias)", "activated = relu(scaled)", "output = add(activated, bias)"],
};

export function WorkspaceProvider({ children }: { children: React.ReactNode }) {
  const [workload, setWorkload] = useState(defaultWorkload);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  return <WorkspaceContext.Provider value={{ workload, setWorkload, analysis, setAnalysis }}>{children}</WorkspaceContext.Provider>;
}

export function useWorkspace() {
  const store = useContext(WorkspaceContext);
  if (!store) throw new Error("useWorkspace must be used within WorkspaceProvider.");
  return store;
}
