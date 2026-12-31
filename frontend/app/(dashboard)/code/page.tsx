"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useState } from "react";
import { api } from "@/app/lib/api";
import { Card, CardContent, CardHeader } from "@/app/components/ui/card";
import { Badge, ErrorState, Loading } from "@/app/components/ui/primitives";
import { PageHeader } from "@/app/components/dashboard/PageHeader";

const Monaco = dynamic(() => import("@monaco-editor/react"), { ssr: false });

export default function CodePage() {
  const [code, setCode] = useState<{ filename: string; source: string; status: string } | null>(null);
  const [error, setError] = useState("");
  const load = useCallback(async () => { try { setCode(await api<typeof code>("/code/cuda")); } catch (reason) { setError(reason instanceof Error ? reason.message : "Could not load source."); } }, []);
  useEffect(() => { const timer = setTimeout(() => void load(), 0); return () => clearTimeout(timer); }, [load]);
  return <><PageHeader eyebrow="Generated code explorer" title="CUDA kernel source" description="Read the actual backend CUDA source used by the optional CuPy NVRTC backend." action={<Badge tone="warning">RUNTIME VERIFICATION PENDING</Badge>} />
    {error ? <ErrorState message={error} retry={() => void load()} /> : !code ? <Loading label="Loading backend source…" /> : <Card><CardHeader title={code.filename} description={code.status} /><CardContent className="p-0"><Monaco height="650px" language="cpp" theme="vs-dark" value={code.source} options={{ readOnly: true, minimap: { enabled: false }, fontSize: 13, padding: { top: 20 } }} /></CardContent></Card>}
  </>;
}
