"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { api } from "@/app/lib/api";
import { Button } from "@/app/components/ui/button";

export default function Plans() {
  const [pro, setPro] = useState<boolean | null>(null);
  const [sandbox, setSandbox] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    api<{pro:boolean; test_mode:boolean}>("/billing/plan").then(data => { setPro(data.pro); setSandbox(data.test_mode); })
      .catch(() => setError("Could not verify your plan. Refresh to retry."));
  }, []);
  async function openBilling() {
    setBusy(true);
    setError("");
    try {
      const result = await api<{url:string; token?:string}>(pro ? "/billing/portal" : "/billing/checkout", {method:"POST"});
      if (result.token) localStorage.setItem("autofuse-session", result.token);
      window.location.assign(result.url);
    } catch {
      setError("Stripe is unavailable. Try again in a moment.");
      setBusy(false);
    }
  }
  return <section className="mx-auto max-w-4xl py-10">
    <p className="font-mono text-xs uppercase tracking-widest text-cyan-300">{pro === null ? "Plans" : sandbox ? "Stripe sandbox" : "Stripe billing"}</p>
    <h1 className="mt-4 text-4xl font-semibold">Choose a plan</h1>
    <p className="mt-4 text-slate-400">{pro !== null && (sandbox ? "Test checkout only. No real charges." : "Renews monthly until canceled.")} Pro access stays in this browser for up to 90 days while your test subscription is active.</p>
    <div className="mt-8 grid gap-5 md:grid-cols-2">
      <article className="flex flex-col rounded-2xl border border-slate-800 bg-slate-900 p-7">
        <h2 className="text-xl">Basic {pro === false && "· Current plan"}</h2>
        <p className="my-6 text-4xl font-semibold">Free</p>
        <ul className="mb-8 flex-1 space-y-3 text-sm text-slate-300"><li>Graph analysis and CPU benchmarks</li><li>WebGPU on compatible devices</li><li>AI tuning up to 65,536 elements</li></ul>
        <Button variant="outline" asChild><Link href="/benchmarks">Run a benchmark</Link></Button>
      </article>
      <article className="flex flex-col rounded-2xl border border-cyan-400/60 bg-slate-900 p-7">
        <h2 className="text-xl text-cyan-300">Pro {pro && "· Current plan"}</h2>
        <p className="my-6 text-4xl font-semibold">€9 <span className="text-sm font-normal text-slate-400">/ month</span></p>
        <ul className="mb-8 flex-1 space-y-3 text-sm text-slate-300"><li>Everything in Basic</li><li>Vector addition tuning up to 1,000,000 elements</li><li>Monthly subscription, cancel in Stripe</li></ul>
        <Button onClick={openBilling} disabled={busy || pro === null}>{busy ? "Opening Stripe…" : pro ? "Manage subscription" : sandbox ? "Try Pro in test mode" : "Subscribe to Pro"}</Button>
        {pro && <Link className="mt-4 text-center text-sm text-cyan-300" href="/optimization">Open AI optimization</Link>}
      </article>
    </div>
    {error && <p role="alert" className="mt-5 text-rose-300">{error}</p>}
  </section>;
}
