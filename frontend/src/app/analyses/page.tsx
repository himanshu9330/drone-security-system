"use client";

import React from "react";
import Link from "next/link";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, Film, FileText, History, PlusCircle, Trash2 } from "lucide-react";
import { deleteSession, fetchHealth, fetchSessions, formatClock } from "@/lib/api";
import { HeaderBar } from "@/components/investigation/HeaderBar";
import { Button } from "@/components/ui/Button";
import { SkeletonCard } from "@/components/ui/Skeleton";
import { EmptyState, ErrorState } from "@/components/ui/StateBox";
import { useToast } from "@/components/ui/Toast";
import { PageTransition } from "@/components/ui/PageTransition";

export default function AnalysesHistoryPage() {
  const queryClient = useQueryClient();
  const { pushToast } = useToast();

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: fetchHealth,
    retry: 1,
  });

  const sessionsQuery = useQuery({
    queryKey: ["sessions"],
    queryFn: fetchSessions,
    retry: 1,
  });

  const deleteMutation = useMutation({
    mutationFn: (sessionId: string) => deleteSession(sessionId),
    onSuccess: (_, sessionId) => {
      queryClient.invalidateQueries({ queryKey: ["sessions"] });
      pushToast(`Deleted "${sessionId}"`, "success");
    },
    onError: (err: Error) => {
      pushToast(err.message || "Could not delete analysis", "error");
    },
  });

  const sessions = sessionsQuery.data ?? [];

  return (
    <div className="min-h-screen bg-ink text-text-primary flex flex-col">
      <HeaderBar health={healthQuery.data} />

      <main className="mx-auto w-full max-w-4xl flex-1 px-4 py-8 sm:px-6">
        <PageTransition className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="font-heading text-2xl font-bold tracking-tight">
              Your Analyses
            </h1>
            <p className="text-xs text-text-muted mt-0.5">
              Private to this browser. Demo data is never mixed into your history.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Link
              href="/analyses/video_footage1"
              className="inline-flex items-center gap-1.5 rounded-md border border-line bg-panel px-3 py-1.5 text-xs text-text-muted hover:border-sodium/60 hover:text-text-primary transition-colors"
            >
              <span className="rounded bg-sodium/15 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-sodium">
                Sample
              </span>
              <span>View sample analysis</span>
            </Link>
            <Link
              href="/"
              className="inline-flex items-center gap-1.5 rounded-md bg-sodium px-3 py-1.5 text-xs font-semibold text-ink hover:brightness-110 transition-all"
            >
              <PlusCircle className="h-3.5 w-3.5" />
              New analysis
            </Link>
          </div>
        </div>

        {sessionsQuery.isLoading ? (
          <div className="space-y-3">
            <SkeletonCard />
            <SkeletonCard />
          </div>
        ) : sessionsQuery.isError ? (
          <ErrorState
            title="Cannot load your analyses"
            description={
              sessionsQuery.error instanceof Error
                ? sessionsQuery.error.message
                : "Backend server is not responding."
            }
            onRetry={() => {
              void sessionsQuery.refetch();
            }}
          />
        ) : sessions.length === 0 ? (
          <EmptyState
            icon={<History className="h-5 w-5" />}
            title="No analyses yet"
            description="Upload a video clip or run a scenario JSON to create your first private analysis."
            action={
              <Link
                href="/"
                className="inline-flex items-center gap-1.5 rounded-md bg-sodium px-3.5 py-2 text-xs font-semibold text-ink hover:brightness-110"
              >
                <PlusCircle className="h-3.5 w-3.5" />
                Start new analysis
              </Link>
            }
          />
        ) : (
          <div className="space-y-2.5">
            {sessions.map((s) => {
              const isVideo = s.source_type === "video";
              const isDeleting =
                deleteMutation.isPending && deleteMutation.variables === s.session_id;
              return (
                <div
                  key={s.session_id}
                  className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-line bg-panel px-4 py-3"
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-line bg-elevated text-sodium">
                      {isVideo ? (
                        <Film className="h-4 w-4" />
                      ) : (
                        <FileText className="h-4 w-4" />
                      )}
                    </span>
                    <div className="min-w-0">
                      <Link
                        href={`/analyses/${encodeURIComponent(s.session_id)}`}
                        className="block truncate font-mono text-sm font-semibold text-text-primary hover:text-sodium"
                      >
                        {s.session_id}
                      </Link>
                      <div className="flex items-center gap-2 text-xs text-text-muted">
                        <span className="capitalize">{s.source_type}</span>
                        {s.created_at && (
                          <span className="font-mono tabular-nums">
                            · {formatClock(s.created_at)}
                          </span>
                        )}
                      </div>
                    </div>
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    <Link
                      href={`/analyses/${encodeURIComponent(s.session_id)}`}
                      className="inline-flex items-center gap-1 rounded-md border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-text-primary hover:border-sodium"
                    >
                      <span>Open</span>
                      <ArrowRight className="h-3.5 w-3.5" />
                    </Link>
                    <Button
                      variant="ghost"
                      size="sm"
                      disabled={isDeleting}
                      aria-label={`Delete ${s.session_id}`}
                      icon={<Trash2 className="h-3.5 w-3.5 text-critical" />}
                      onClick={() => deleteMutation.mutate(s.session_id)}
                    >
                      Delete
                    </Button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
        </PageTransition>
      </main>
    </div>
  );
}
