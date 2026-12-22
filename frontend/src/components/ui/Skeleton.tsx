import React from "react";

export function Skeleton({ className = "h-4 w-full" }: { className?: string }) {
  return (
    <div
      className={`animate-pulse rounded-md bg-raised/80 ${className}`}
      aria-hidden="true"
    />
  );
}

export function SkeletonCard() {
  return (
    <div className="rounded-xl border border-line bg-surface p-4 space-y-3">
      <Skeleton className="h-4 w-1/3" />
      <Skeleton className="h-3 w-full" />
      <Skeleton className="h-3 w-4/5" />
    </div>
  );
}

export function InvestigationSkeleton() {
  return (
    <div className="space-y-4" aria-busy="true" aria-label="Loading analysis">
      <SkeletonCard />
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.85fr)_minmax(320px,1fr)]">
        <div className="space-y-3">
          <div className="rounded-lg border border-line bg-surface p-4 space-y-3">
            <Skeleton className="h-[260px] w-full rounded-md" />
            <Skeleton className="h-8 w-1/2" />
          </div>
          <Skeleton className="h-14 w-full rounded-lg" />
        </div>
        <SkeletonCard />
      </div>
    </div>
  );
}
