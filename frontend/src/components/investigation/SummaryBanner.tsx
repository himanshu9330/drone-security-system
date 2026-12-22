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
    <section className="space-y-2.5">
      {summary.basic_only && (
        <div className="flex items-center gap-2.5 rounded-lg border border-medium/40 bg-medium/10 px-4 py-2 text-xs sm:text-sm text-text">
          <AlertTriangle className="h-4 w-4 shrink-0 text-medium" />
          <span>
            <strong>Basic analysis only</strong>, vision model did not run. Detections and descriptions rely on motion and size heuristics.
          </span>
        </div>
      )}

      <div className="rounded-lg border border-line bg-surface px-4 py-3 space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <SeverityBadge severity={sev} />
          <p className="text-sm sm:text-base font-medium text-text leading-snug">
            {summary.summary}
          </p>
        </div>

        <div className="flex flex-col gap-1.5 sm:flex-row sm:items-center sm:justify-between">
          <p className="flex items-start gap-1.5 text-xs sm:text-sm text-accent min-w-0">
            <ArrowRight className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>{summary.top_recommendation}</span>
          </p>

          <div
            data-testid="summary-compact-stats"
            className="flex flex-wrap items-center gap-2 font-mono text-xs text-muted tabular-nums shrink-0"
          >
            <span className="text-text font-medium">{frameCount} frames</span>
            <span aria-hidden="true">·</span>
            <span>{detectionCount} detections</span>
            <span aria-hidden="true">·</span>
            <span className={totalAlerts > 0 ? "text-critical font-semibold" : ""}>
              {totalAlerts} alerts
            </span>
            <span aria-hidden="true">·</span>
            <span>{eventCount} events</span>
          </div>
        </div>
      </div>
    </section>
  );
}
