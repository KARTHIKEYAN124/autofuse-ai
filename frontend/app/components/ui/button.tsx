import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cn } from "@/app/lib/utils";

export function Button({ className, variant = "default", size = "default", asChild = false, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "default" | "secondary" | "ghost" | "outline"; size?: "default" | "sm" | "icon"; asChild?: boolean }) {
  const Comp = asChild ? Slot : "button";
  return <Comp className={cn("inline-flex items-center justify-center gap-2 rounded-md text-sm font-medium transition-colors disabled:pointer-events-none disabled:opacity-45 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400", variant === "default" && "bg-cyan-400 text-slate-950 hover:bg-cyan-300", variant === "secondary" && "bg-slate-800 text-slate-100 hover:bg-slate-700", variant === "outline" && "border border-slate-700 text-slate-200 hover:bg-slate-800", variant === "ghost" && "text-slate-400 hover:bg-slate-800 hover:text-slate-100", size === "default" && "h-10 px-4", size === "sm" && "h-8 px-3 text-xs", size === "icon" && "h-9 w-9", className)} {...props} />;
}
