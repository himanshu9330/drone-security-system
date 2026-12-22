"use client";

import React from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight, Cpu, Search, Upload } from "lucide-react";
import { fetchHealth } from "@/lib/api";
import { HeaderBar } from "@/components/investigation/HeaderBar";
import { UploadWorkspace } from "@/components/investigation/UploadWorkspace";

const STEPS = [
  {
    icon: Upload,
    title: "Upload",
    detail: "Drop a drone or security clip (.mp4, .mov, .avi) or scenario JSON.",
  },
  {
    icon: Cpu,
    title: "Analyse",
    detail: "Vision perception and deterministic rules index every frame.",
  },
  {
    icon: Search,
    title: "Investigate",
    detail: "Scrub the timeline, inspect evidence boxes, and ask questions.",
  },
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
    <div className="min-h-screen bg-ink text-text-primary flex flex-col">
      <HeaderBar health={healthQuery.data} />

      <main className="mx-auto w-full max-w-3xl flex-1 px-4 py-8 sm:px-6 sm:py-12 space-y-8">
        <div className="space-y-3 text-center">
          <h1 className="font-heading text-3xl sm:text-4xl font-bold tracking-tight text-text-primary">
            Drone Security Analysis
          </h1>
          <p className="text-sm sm:text-base text-text-muted max-w-xl mx-auto">
            Upload drone or fixed-camera footage to extract objects, timeline events, and rule-based security alerts.
          </p>
        </div>

        {/* Three short steps */}
        <div className="grid gap-3 sm:grid-cols-3">
          {STEPS.map((step, idx) => {
            const Icon = step.icon;
            return (
              <div
                key={step.title}
                className="rounded-lg border border-line bg-panel/70 p-3.5 text-left space-y-1.5"
              >
                <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-sodium">
                  <Icon className="h-3.5 w-3.5" />
                  <span>
                    {idx + 1}. {step.title}
                  </span>
                </div>
                <p className="text-xs text-text-muted leading-relaxed">
                  {step.detail}
                </p>
              </div>
            );
          })}
        </div>

        {/* Large drag-and-drop upload area + secondary scenario JSON */}
        <UploadWorkspace
          demoMode={isHostedDemo}
          health={healthQuery.data}
          onSessionReady={(sessionId) => {
            router.push(`/analyses/${encodeURIComponent(sessionId)}`);
          }}
        />

        {/* Sample analysis link (opened only on click) */}
        <div className="flex items-center justify-center pt-1">
          <Link
            href="/analyses/video_footage1"
            className="inline-flex items-center gap-2 rounded-full border border-line bg-panel px-4 py-1.5 text-xs text-text-muted hover:border-sodium/60 hover:text-text-primary transition-colors"
          >
            <span className="rounded bg-sodium/15 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-sodium">
              Sample
            </span>
            <span>View sample analysis</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      </main>
    </div>
  );
}
