"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, BarChart3, Beaker, Blocks, BrainCircuit, Code2, CreditCard, History, Home, Menu, Network, X, Zap } from "lucide-react";
import { useState } from "react";
import { cn } from "@/app/lib/utils";
import { Button } from "@/app/components/ui/button";

const navigation = [
  { href: "/dashboard", label: "Overview", icon: Home },
  { href: "/workload", label: "Workload editor", icon: Blocks },
  { href: "/graph", label: "Graph visualizer", icon: Network },
  { href: "/optimization", label: "AI optimization", icon: BrainCircuit },
  { href: "/benchmarks", label: "Live benchmarks", icon: Activity },
  { href: "/comparison", label: "Performance comparison", icon: BarChart3 },
  { href: "/code", label: "Generated code", icon: Code2 },
  { href: "/simulation", label: "Simulation lab", icon: Beaker },
  { href: "/plans", label: "Plans & billing", icon: CreditCard },
  { href: "/history", label: "Experiment history", icon: History },
];

export default function DashboardShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);
  return <div className="min-h-screen bg-slate-950 text-slate-100">
    <header className="sticky top-0 z-40 flex h-16 items-center justify-between border-b border-slate-800 bg-slate-950/95 px-4 backdrop-blur lg:px-6">
      <Link href="/" className="flex items-center gap-3"><span className="grid h-8 w-8 place-items-center rounded-lg bg-cyan-400 text-slate-950"><Zap size={17} strokeWidth={2.5} /></span><span className="font-semibold tracking-tight">AutoFuse <span className="text-cyan-400">AI</span></span></Link>
      <div className="hidden items-center gap-3 md:flex"><span className="font-mono text-[10px] text-slate-500">HPC RESEARCH WORKBENCH</span><span className="h-1.5 w-1.5 rounded-full bg-cyan-400" /></div>
      <Button variant="ghost" size="icon" className="md:hidden" onClick={() => setOpen(!open)} aria-label="Toggle navigation">{open ? <X size={20} /> : <Menu size={20} />}</Button>
    </header>
    <div className="flex">
      <aside className={cn("fixed inset-y-0 left-0 z-30 w-64 border-r border-slate-800 bg-slate-950 pt-16 transition-transform md:translate-x-0", open ? "translate-x-0" : "-translate-x-full")}>
        <nav className="max-h-[calc(100dvh-11rem)] overflow-y-auto space-y-1 p-4">{navigation.map(({ href, label, icon: Icon }) => <Link key={href} href={href} onClick={() => setOpen(false)} className={cn("flex items-center gap-3 rounded-md px-3 py-2.5 text-sm transition-colors", pathname === href ? "bg-cyan-400/10 font-medium text-cyan-300" : "text-slate-400 hover:bg-slate-900 hover:text-slate-100")}><Icon size={16} />{label}</Link>)}</nav>
        <div className="absolute bottom-0 w-full border-t border-slate-800 p-4"><p className="font-mono text-[10px] text-slate-600">CPU-FIRST · GPU OPTIONAL</p><p className="mt-2 text-xs leading-5 text-slate-500">Only measured results are displayed. GPU status is shown when unavailable.</p></div>
      </aside>
      {open && <button aria-label="Close navigation" className="fixed inset-0 z-20 bg-black/50 md:hidden" onClick={() => setOpen(false)} />}
      <main className="min-w-0 flex-1 p-4 sm:p-6 md:ml-64 lg:p-8">{children}</main>
    </div>
  </div>;
}
