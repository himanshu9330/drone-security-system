"use client";

import React, { Suspense, useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useParams, useRouter, useSearchParams } from "next/navigation";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ShieldAlert } from "lucide-react";
import {
  ackAlert,
  fetchAlerts,
  fetchDetections,
  fetchEvents,
  fetchFrames,
  fetchHealth,
  fetchSummary,
  fetchTelemetry,
} from "@/lib/api";
import { HeaderBar } from "@/components/investigation/HeaderBar";
import { SummaryBanner } from "@/components/investigation/SummaryBanner";
import { FrameViewer } from "@/components/investigation/FrameViewer";
import { IncidentTimeline } from "@/components/investigation/IncidentTimeline";
import { RightRail } from "@/components/investigation/RightRail";
import { DetailsStrip } from "@/components/investigation/DetailsStrip";
import { AskPanel } from "@/components/investigation/AskPanel";
import { InvestigationSkeleton, SkeletonCard } from "@/components/ui/Skeleton";
import { EmptyState, ErrorState } from "@/components/ui/StateBox";
import { useToast } from "@/components/ui/Toast";
import { PageTransition } from "@/components/ui/PageTransition";

function AnalysisDetailContent() {
  const params = useParams<{ id: string }>();
  const router = useRouter();
  const searchParams = useSearchParams();
  const queryClient = useQueryClient();
  const { pushToast } = useToast();

  const rawId = params?.id ?? "";
  const sessionId = decodeURIComponent(Array.isArray(rawId) ? rawId[0] : rawId);
  const urlFrame = searchParams.get("frame");

  const [isPlaying, setIsPlaying] = useState(false);
  const [selectedDetectionId, setSelectedDetectionId] = useState<number | null>(null);
  const [askOpen, setAskOpen] = useState(false);

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: fetchHealth,
    retry: 1,
  });

  const summaryQuery = useQuery({
    queryKey: ["summary", sessionId],
    queryFn: () => fetchSummary(sessionId),
    enabled: Boolean(sessionId),
    retry: false,
  });

  const canLoadDetails = Boolean(sessionId) && summaryQuery.isSuccess;

  const framesQuery = useQuery({
    queryKey: ["frames", sessionId],
    queryFn: () => fetchFrames(sessionId),
    enabled: canLoadDetails,
  });

  const detectionsQuery = useQuery({
    queryKey: ["detections", sessionId],
    queryFn: () => fetchDetections(sessionId),
    enabled: canLoadDetails,
  });

  const alertsQuery = useQuery({
    queryKey: ["alerts", sessionId],
    queryFn: () => fetchAlerts(sessionId),
    enabled: canLoadDetails,
  });

  const eventsQuery = useQuery({
    queryKey: ["events", sessionId],
    queryFn: () => fetchEvents(sessionId),
    enabled: canLoadDetails,
  });

  const telemetryQuery = useQuery({
    queryKey: ["telemetry", sessionId],
    queryFn: () => fetchTelemetry(sessionId),
    enabled: canLoadDetails,
  });

  const frames = useMemo(() => framesQuery.data ?? [], [framesQuery.data]);
  const detections = useMemo(() => detectionsQuery.data ?? [], [detectionsQuery.data]);
  const alerts = useMemo(() => alertsQuery.data ?? [], [alertsQuery.data]);
  const events = useMemo(() => eventsQuery.data ?? [], [eventsQuery.data]);
  const telemetry = useMemo(() => telemetryQuery.data ?? [], [telemetryQuery.data]);

  const currentIndex = useMemo(() => {
    if (frames.length === 0) return 0;
    if (urlFrame) {
      const idx = frames.findIndex((f) => f.frame_id === urlFrame);
      if (idx >= 0) return idx;
    }
    return 0;
  }, [frames, urlFrame]);

  const currentFrame = frames[currentIndex] ?? null;

  const updateFrameInUrl = useCallback(
    (nextFrameId: string) => {
      if (!sessionId) return;
      const nextParams = new URLSearchParams(searchParams.toString());
      nextParams.set("frame", nextFrameId);
      router.replace(
        `/analyses/${encodeURIComponent(sessionId)}?${nextParams.toString()}`,
        { scroll: false }
      );
    },
    [router, searchParams, sessionId]
  );

  // Keep frame query param synced once frames load
  useEffect(() => {
    if (currentFrame && urlFrame !== currentFrame.frame_id) {
      updateFrameInUrl(currentFrame.frame_id);
    }
  }, [currentFrame, urlFrame, updateFrameInUrl]);

  const selectIndex = useCallback(
    (index: number) => {
      if (frames.length === 0) return;
      const clamped = Math.max(0, Math.min(frames.length - 1, index));
      const target = frames[clamped];
      if (target) {
        setSelectedDetectionId(null);
        updateFrameInUrl(target.frame_id);
      }
    },
    [frames, updateFrameInUrl]
  );

  const jumpToFrame = useCallback(
    (frameId: string) => {
      setIsPlaying(false);
      const idx = frames.findIndex((f) => f.frame_id === frameId);
      if (idx >= 0) selectIndex(idx);
    },
    [frames, selectIndex]
  );

  useEffect(() => {
    if (!isPlaying || frames.length <= 1) return;
    const id = window.setInterval(() => {
      const next = currentIndex + 1;
      if (next >= frames.length) {
        setIsPlaying(false);
      } else {
        selectIndex(next);
      }
    }, 900);
    return () => window.clearInterval(id);
  }, [isPlaying, currentIndex, frames.length, selectIndex]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setIsPlaying(false);
        selectIndex(currentIndex - 1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setIsPlaying(false);
        selectIndex(currentIndex + 1);
      } else if (e.code === "Space") {
        e.preventDefault();
        if (frames.length <= 1) return;
        setIsPlaying((prev) => {
          if (!prev && currentIndex >= frames.length - 1) {
            selectIndex(0);
          }
          return !prev;
        });
      } else if (e.key === "a" || e.key === "A") {
        e.preventDefault();
        setAskOpen((prev) => !prev);
      } else if (e.key === "Escape") {
        setAskOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [currentIndex, frames.length, selectIndex]);

  const ackMutation = useMutation({
    mutationFn: ({ alertId, acknowledged }: { alertId: string; acknowledged: boolean }) =>
      ackAlert(alertId, sessionId, acknowledged),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ["alerts", sessionId] });
      pushToast(
        res.acknowledged ? "Alert acknowledged" : "Alert reopened",
        "success"
      );
    },
    onError: (err: Error) => {
      pushToast(err.message || "Could not update alert", "error");
    },
  });

  const frameDetections = useMemo(() => {
    if (!currentFrame) return [];
    return detections.filter((d) => d.frame_id === currentFrame.frame_id);
  }, [detections, currentFrame]);

  if (summaryQuery.isLoading) {
    return (
      <div className="min-h-screen bg-bg text-text flex flex-col">
        <HeaderBar health={healthQuery.data} activeSession={sessionId} />
        <main className="mx-auto w-full max-w-[1440px] p-4 sm:p-6">
          <InvestigationSkeleton />
        </main>
      </div>
    );
  }

  if (summaryQuery.isError || !summaryQuery.data) {
    return (
      <div className="min-h-screen bg-ink text-text-primary flex flex-col">
        <HeaderBar health={healthQuery.data} />
        <main className="flex-1 flex items-center justify-center p-6">
          <div className="max-w-md w-full">
            <EmptyState
              icon={<ShieldAlert className="h-6 w-6 text-critical" />}
              title="Analysis not found"
              description={`No analysis "${sessionId}" exists for your session, or it belongs to another visitor.`}
              action={
                <div className="flex items-center justify-center gap-2">
                  <Link
                    href="/"
                    className="rounded-md bg-sodium px-3.5 py-2 text-xs font-semibold text-ink hover:brightness-110"
                  >
                    New analysis
                  </Link>
                  <Link
                    href="/analyses"
                    className="rounded-md border border-line bg-elevated px-3.5 py-2 text-xs font-medium text-text-primary hover:border-sodium"
                  >
                    History
                  </Link>
                </div>
              }
            />
          </div>
        </main>
      </div>
    );
  }

  const isSample = Boolean(summaryQuery.data.is_sample);

  return (
    <div className="min-h-screen bg-ink text-text-primary flex flex-col">
      <HeaderBar
        health={healthQuery.data}
        activeSession={sessionId}
        isSample={isSample}
        onOpenAsk={() => setAskOpen(true)}
      />

      <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-4 sm:px-6">
        <PageTransition className="space-y-4">
        <SummaryBanner summary={summaryQuery.data} />

        <div className="grid gap-4 lg:grid-cols-[minmax(0,1.85fr)_minmax(320px,1fr)] items-start">
          <div className="space-y-3 min-w-0">
            {framesQuery.isLoading ? (
              <SkeletonCard />
            ) : framesQuery.isError ? (
              <ErrorState
                title="Failed to load frames"
                description={
                  framesQuery.error instanceof Error
                    ? framesQuery.error.message
                    : "Unexpected error"
                }
                onRetry={() => {
                  void framesQuery.refetch();
                }}
              />
            ) : (
              <>
                <FrameViewer
                  sessionId={sessionId}
                  frame={currentFrame}
                  frameIndex={currentIndex}
                  totalFrames={frames.length}
                  detections={frameDetections}
                  isPlaying={isPlaying}
                  onPrev={() => {
                    setIsPlaying(false);
                    selectIndex(currentIndex - 1);
                  }}
                  onNext={() => {
                    setIsPlaying(false);
                    selectIndex(currentIndex + 1);
                  }}
                  onTogglePlay={() => {
                    if (frames.length <= 1) return;
                    setIsPlaying((prev) => {
                      if (!prev && currentIndex >= frames.length - 1) {
                        selectIndex(0);
                      }
                      return !prev;
                    });
                  }}
                  selectedDetectionId={selectedDetectionId}
                  onSelectDetection={setSelectedDetectionId}
                />

                <IncidentTimeline
                  sessionId={sessionId}
                  frames={frames}
                  alerts={alerts}
                  currentIndex={currentIndex}
                  onSelectIndex={(idx) => {
                    setIsPlaying(false);
                    selectIndex(idx);
                  }}
                />
              </>
            )}
          </div>

          <RightRail
            alerts={alerts}
            detections={detections}
            currentFrameId={currentFrame?.frame_id ?? null}
            onJumpToFrame={jumpToFrame}
            onAckAlert={(alertId, acknowledged) =>
              ackMutation.mutate({ alertId, acknowledged })
            }
            ackPendingId={
              ackMutation.isPending ? ackMutation.variables?.alertId : null
            }
            selectedDetectionId={selectedDetectionId}
            onSelectDetection={setSelectedDetectionId}
          />
        </div>

        <DetailsStrip
          events={events}
          telemetry={telemetry}
          currentFrameId={currentFrame?.frame_id ?? null}
          onJumpToFrame={jumpToFrame}
        />
        </PageTransition>
      </main>

      <AskPanel
        open={askOpen}
        onClose={() => setAskOpen(false)}
        sessionId={sessionId}
        hasImages={frames.some((f) => f.has_image)}
        onJumpToFrame={jumpToFrame}
      />
    </div>
  );
}

export default function AnalysisDetailPage() {
  return (
    <Suspense
      fallback={
        <div className="min-h-screen bg-ink p-6 space-y-4 max-w-[1440px] mx-auto">
          <SkeletonCard />
          <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_380px]">
            <SkeletonCard />
            <SkeletonCard />
          </div>
        </div>
      }
    >
      <AnalysisDetailContent />
    </Suspense>
  );
}
