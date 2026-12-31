import type { ReactNode } from "react";
import { cn } from "@/app/lib/utils";

export function Card({ children, className }: { children: ReactNode; className?: string }) { return <section className={cn("rounded-xl border border-slate-800 bg-slate-900/65 shadow-lg shadow-black/10", className)}>{children}</section>; }
export function CardHeader({ title, description, action }: { title: string; description?: string; action?: ReactNode }) { return <div className="flex items-start justify-between gap-4 border-b border-slate-800 px-5 py-4"><div><h2 className="text-sm font-semibold text-slate-100">{title}</h2>{description && <p className="mt-1 text-xs leading-5 text-slate-500">{description}</p>}</div>{action}</div>; }
export function CardContent({ children, className }: { children: ReactNode; className?: string }) { return <div className={cn("p-5", className)}>{children}</div>; }
