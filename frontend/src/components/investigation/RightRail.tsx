"use client";

import React, { useMemo, useState } from "react";
import { Check, CheckCircle2, MapPin, ShieldAlert, Box } from "lucide-react";
import type { AlertItem, DetectionItem } from "@/lib/api";
import { cleanZoneLabel, formatClock } from "@/lib/api";
import { Button } from "@/components/ui/Button";
import { SeverityBadge } from "@/components/ui/SeverityBadge";
import { EmptyState } from "@/components/ui/StateBox";
import { Tabs } from "@/components/ui/Tabs";

interface RightRailProps {
  alerts: AlertItem[];
  detections: DetectionItem[];
  currentFrameId: string | null;
  onJumpToFrame: (frameId: string) => void;
  onAckAlert: (alertId: string, acknowledged: boolean) => void;
  ackPendingId?: string | null;
  selectedDetectionId?: number | null;
  onSelectDetection?: (id: number | null) => void;
}

const SEV_FILTERS = ["all", "critical", "high", "medium", "low"] as const;

export function RightRail({
  alerts,
  detections,
  currentFrameId,
  onJumpToFrame,
  onAckAlert,
  ackPendingId,
  selectedDetectionId,
  onSelectDetection,
}: RightRailProps) {
  const [tab, setTab] = useState("alerts");
  const [sevFilter, setSevFilter] = useState<(typeof SEV_FILTERS)[number]>("all");
  const [objectScope, setObjectScope] = useState<"frame" | "session">("frame");

  const filteredAlerts = useMemo(() => {
    if (sevFilter === "all") return alerts;
    return alerts.filter((a) => a.severity.toLowerCase() === sevFilter);
  }, [alerts, sevFilter]);

  const visibleDetections = useMemo(() => {
    if (objectScope === "session") return detections;
    if (!currentFrameId) return [];
    return detections.filter((d) => d.frame_id === currentFrameId);
  }, [detections, objectScope, currentFrameId]);

  const frameDetectionsCount = useMemo(() => {
    if (!currentFrameId) return 0;
    return detections.filter((d) => d.frame_id === currentFrameId).length;
  }, [detections, currentFrameId]);

  return (
    <aside className="flex flex-col rounded-lg border border-line bg-panel overflow-hidden">
      <div className="border-b border-line px-3 py-2">
        <Tabs
          activeId={tab}
          onChange={setTab}
          items={[
            { id: "alerts", label: "Alerts", count: alerts.length },
            { id: "objects", label: "Objects", count: frameDetectionsCount },
          ]}
        />
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-3 max-h-[520px]">
        {tab === "alerts" ? (
          <>
            <div className="flex flex-wrap gap-1.5">
              {SEV_FILTERS.map((sev) => (
                <button
                  key={sev}
                  type="button"
                  onClick={() => setSevFilter(sev)}
                  className={`rounded-full px-2.5 py-0.5 text-xs font-medium capitalize transition-colors ${
                    sevFilter === sev
                      ? "bg-sodium text-ink"
                      : "border border-line bg-elevated/50 text-text-muted hover:text-text-primary"
                  }`}
                >
                  {sev}
                </button>
              ))}
            </div>

            {filteredAlerts.length === 0 ? (
              <EmptyState
                icon={<ShieldAlert className="h-5 w-5" />}
                title="No alerts match"
                description={
                  sevFilter === "all"
                    ? "No security alerts were raised in this session."
                    : `No ${sevFilter} alerts found in this session.`
                }
              />
            ) : (
              <div className="space-y-2.5">
                {filteredAlerts.map((al) => {
                  const isBusy = ackPendingId === al.alert_id;
                  return (
                    <div
                      key={al.alert_id}
                      className={`rounded-md border p-3 space-y-2 transition-colors ${
                        al.acknowledged
                          ? "border-line/60 bg-ink/40 opacity-75"
                          : "border-line bg-elevated/40"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <SeverityBadge severity={al.severity} />
                        <span className="font-mono text-xs text-text-muted tabular-nums">
                          {formatClock(al.ts)}
                        </span>
                      </div>

                      <p className="text-sm font-medium text-text-primary leading-snug">
                        {al.message}
                      </p>

                      {al.recommendation && (
                        <p className="text-xs text-text-muted leading-relaxed">
                          {al.recommendation}
                        </p>
                      )}

                      <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                        <div className="flex flex-wrap items-center gap-1">
                          {al.zone && al.zone.toLowerCase() !== "unknown" && (
                            <span className="inline-flex items-center gap-1 rounded bg-ink px-1.5 py-0.5 text-[11px] text-text-muted border border-line">
                              <MapPin className="h-2.5 w-2.5" />
                              {cleanZoneLabel(al.zone)}
                            </span>
                          )}
                          {(al.frame_ids ?? []).map((fid) => (
                            <button
                              key={fid}
                              type="button"
                              onClick={() => onJumpToFrame(fid)}
                              className={`rounded px-1.5 py-0.5 font-mono text-[11px] font-medium transition-colors ${
                                fid === currentFrameId
                                  ? "bg-sodium text-ink"
                                  : "border border-line bg-ink text-sodium hover:border-sodium"
                              }`}
                            >
                              {fid}
                            </button>
                          ))}
                        </div>

                        <Button
                          variant={al.acknowledged ? "ghost" : "secondary"}
                          size="sm"
                          disabled={isBusy}
                          onClick={() => onAckAlert(al.alert_id, !al.acknowledged)}
                          icon={
                            al.acknowledged ? (
                              <CheckCircle2 className="h-3.5 w-3.5 text-ok" />
                            ) : (
                              <Check className="h-3.5 w-3.5" />
                            )
                          }
                        >
                          {al.acknowledged ? "Acked" : "Acknowledge"}
                        </Button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </>
        ) : (
          <>
            <div className="flex items-center justify-between gap-2">
              <div className="flex rounded-md border border-line bg-ink p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setObjectScope("frame")}
                  className={`rounded px-2.5 py-1 font-medium transition-colors ${
                    objectScope === "frame"
                      ? "bg-elevated text-sodium"
                      : "text-text-muted hover:text-text-primary"
                  }`}
                >
                  This frame ({frameDetectionsCount})
                </button>
                <button
                  type="button"
                  onClick={() => setObjectScope("session")}
                  className={`rounded px-2.5 py-1 font-medium transition-colors ${
                    objectScope === "session"
                      ? "bg-elevated text-sodium"
                      : "text-text-muted hover:text-text-primary"
                  }`}
                >
                  All ({detections.length})
                </button>
              </div>
            </div>

            {visibleDetections.length === 0 ? (
              <EmptyState
                icon={<Box className="h-5 w-5" />}
                title="No objects detected"
                description={
                  objectScope === "frame"
                    ? "No objects were detected in this frame."
                    : "No object detections recorded for this session."
                }
              />
            ) : (
              <div className="space-y-2">
                {visibleDetections.map((det) => {
                  const hasBox = Array.isArray(det.bbox) && det.bbox.length === 4;
                  const isSelected = selectedDetectionId === det.id;
                  return (
                    <div
                      key={det.id}
                      onMouseEnter={() => onSelectDetection?.(det.id)}
                      onMouseLeave={() => onSelectDetection?.(null)}
                      onClick={() => {
                        if (objectScope === "session") onJumpToFrame(det.frame_id);
                      }}
                      className={`rounded-md border p-2.5 text-xs space-y-1 transition-colors ${
                        objectScope === "session" ? "cursor-pointer" : ""
                      } ${
                        isSelected
                          ? "border-sodium bg-sodium/10"
                          : "border-line bg-elevated/40 hover:border-line"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5 font-medium text-text-primary">
                          <span className="capitalize text-sm">{det.label}</span>
                          {det.color && (
                            <span className="text-text-muted">({det.color})</span>
                          )}
                          {det.adjacent_to_vehicle && (
                            <span className="rounded bg-critical/20 px-1.5 py-0.5 text-[10px] font-semibold text-critical">
                              near vehicle
                            </span>
                          )}
                        </div>
                        <span className="font-mono text-text-muted tabular-nums">
                          {det.frame_id} · {Math.round(det.confidence * 100)}%
                        </span>
                      </div>

                      {det.description && (
                        <p className="text-text-primary/90 leading-snug">
                          {det.description}
                        </p>
                      )}

                      <div className="flex flex-wrap items-center gap-2 text-[11px] text-text-muted">
                        <span>Zone: {cleanZoneLabel(det.zone)}</span>
                        {det.activity && det.activity !== "unknown" && (
                          <span>· {det.activity}</span>
                        )}
                        {!hasBox && (
                          <span className="rounded border border-line px-1 py-0.2 text-[10px]">
                            no box
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </>
        )}
      </div>
    </aside>
  );
}
