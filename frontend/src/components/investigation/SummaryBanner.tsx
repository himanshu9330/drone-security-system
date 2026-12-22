"use client";

import React from "react";
import { ArrowRight, AlertTriangle } from "lucide-react";
import type { SessionSummaryResponse } from "@/lib/api";
import { SeverityBadge } from "@/components/ui/SeverityBadge";

interface SummaryBannerProps {
  summary: SessionSummaryResponse;
}

export function SummaryBanner({ summary }: SummaryBannerProps) {
  const sev = summary.worst_severity || "info";
  const stats = summary.stats ?? {};
  const frameCount = Number(stats.frame_count ?? 0);
  const detectionCount = Number(stats.detection_count ?? 0);
  const totalAlerts = Number(stats.total_alerts ?? 0);
  const eventCount = Number(stats.event_count ?? 0);

  return (
    <section className="space-y-3">
      {summary.basic_only && (
        <div className="flex items-center gap-2.5 rounded-lg border border-medium/40 bg-medium/10 px-4 py-2.5 text-sm text-text-primary">
          <AlertTriangle className="h-4 w-4 shrink-0 text-medium" />
          <span>
            <strong>Basic analysis only</strong>, vision model did not run. Detections and descriptions rely on motion and size heuristics.
          </span>
        </div>
      )}

      <div className="rounded-lg border border-line bg-panel p-3">
        <div className="flex flex-col gap-2.5 lg:flex-row lg:items-center lg:justify-between">
          <div className="space-y-1 min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <SeverityBadge severity={sev} />
              <span className="text-xs font-medium uppercase tracking-wider text-text-muted">
                Incident Summary
              </span>
            </div>
            <p className="text-sm sm:text-base font-medium text-text-primary leading-snug">
              {summary.summary}
            </p>
            <p className="flex items-start gap-1.5 text-xs sm:text-sm text-sodium">
              <ArrowRight className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span>{summary.top_recommendation}</span>
            </p>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 sm:gap-3 shrink-0 border-t border-line pt-3 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-4">
            <StatPill label="Frames" value={frameCount} />
            <StatPill label="Detections" value={detectionCount} />
            <StatPill label="Alerts" value={totalAlerts} highlight={totalAlerts > 0} />
            <StatPill label="Events" value={eventCount} />
          </div>
        </div>
      </div>
    </section>
  );
}

function StatPill({
  label,
  value,
  highlight = false,
}: {
  label: string;
  value: number;
  highlight?: boolean;
}) {
  return (
    <div className="rounded-md border border-line bg-elevated/60 px-3 py-1.5 text-center">
      <div
        className={`font-heading text-lg font-bold tabular-nums leading-tight ${
          highlight ? "text-critical" : "text-text-primary"
        }`}
      >
        {value}
      </div>
      <div className="text-[11px] uppercase tracking-wider text-text-muted">
        {label}
      </div>
    </div>
  );
}
