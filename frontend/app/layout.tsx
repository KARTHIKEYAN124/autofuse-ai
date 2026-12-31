import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "AutoFuse AI | HPC Optimization Workbench",
  description: "Measured graph optimization, kernel tuning, and scientific simulation.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col">
        {process.env.NEXT_PUBLIC_API_URL === "https://autofuse-graph-api.vercel.app" && (
          <aside className="bg-slate-900 px-4 py-2 text-center text-sm text-cyan-100">
            CPU demo · Graph analysis, OpenMP benchmarks and XGBoost tuning run on Vercel. Choose WebGPU in Benchmarks to run on your device.
          </aside>
        )}
        {children}</body>
    </html>
  );
}
