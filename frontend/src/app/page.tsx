"use client";

import React from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight, Cpu, Search, Upload } from "lucide-react";
import { fetchHealth } from "@/lib/api";
import { HeaderBar } from "@/components/investigation/HeaderBar";
import { UploadWorkspace } from "@/components/investigation/UploadWorkspace";
import { PageTransition } from "@/components/ui/PageTransition";

const STEPS = [
  { icon: Upload, label: "1. Upload" },
  { icon: Cpu, label: "2. Analyse" },
  { icon: Search, label: "3. Investigate" },
];

export default function StartPage() {
  const router = useRouter();
  const isHostedDemo = process.env.NEXT_PUBLIC_DEMO_MODE === "true";

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: fetchHealth,
    retry: 1,
  });

  return (
    <div className="min-h-screen bg-bg text-text flex flex-col">
      <HeaderBar health={healthQuery.data} />

      <main className="mx-auto w-full max-w-3xl flex-1 px-4 py-7 sm:px-6 sm:py-10">
        <PageTransition className="space-y-6">
        <div className="space-y-2.5 text-center">
          <h1 className="font-heading text-3xl sm:text-5xl font-bold tracking-tight text-text">
            Drone Security Analysis
          </h1>
          <p className="text-sm sm:text-base text-muted mx-auto">
            Upload drone or fixed-camera footage to extract objects, timeline events, and security alerts.
          </p>
        </div>

        {/* Large drag-and-drop upload zone + secondary scenario JSON */}
        <UploadWorkspace
          demoMode={isHostedDemo}
          health={healthQuery.data}
          onSessionReady={(sessionId) => {
            router.push(`/analyses/${encodeURIComponent(sessionId)}`);
          }}
        />

        {/* Three steps in a single row */}
        <div className="grid grid-cols-3 gap-2 sm:gap-3">
          {STEPS.map((step) => {
            const Icon = step.icon;
            return (
              <div
                key={step.label}
                className="flex items-center justify-center gap-1.5 sm:gap-2 rounded-lg border border-line bg-surface/70 px-2 py-2.5 sm:px-3 text-[11px] sm:text-xs font-medium text-muted"
              >
                <Icon className="h-3.5 w-3.5 shrink-0 text-accent" />
                <span className="truncate text-text">{step.label}</span>
              </div>
            );
          })}
        </div>

        {/* Small sample analysis link (opened only on click) */}
        <div className="flex items-center justify-center">
          <Link
            href="/analyses/video_footage1"
            className="inline-flex items-center gap-1.5 text-xs text-muted hover:text-text transition-colors"
          >
            <span className="rounded border border-line bg-surface px-1.5 py-0.5 text-[10px] font-mono uppercase tracking-wider text-accent">
              Sample
            </span>
            <span>View sample analysis</span>
            <ArrowRight className="h-3 w-3" />
          </Link>
        </div>
        </PageTransition>
      </main>
    </div>
  );
}
