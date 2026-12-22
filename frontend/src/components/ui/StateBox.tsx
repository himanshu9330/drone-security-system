import React from "react";
import { AlertTriangle, Gauge, Inbox, RefreshCw, WifiOff } from "lucide-react";
import { Button } from "./Button";

export function EmptyState({
  title,
  description,
  icon,
  action,
}: {
  title: string;
  description: string;
  icon?: React.ReactNode;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-line bg-surface/50 px-6 py-8 text-center">
      <div className="mb-2.5 flex h-10 w-10 items-center justify-center rounded-full bg-raised text-muted">
        {icon ?? <Inbox className="h-5 w-5" />}
      </div>
      <h3 className="font-heading text-base font-semibold text-text">{title}</h3>
      <p className="mt-1 max-w-sm text-xs text-muted">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ErrorState({
  title = "Unable to load data",
  description,
  onRetry,
}: {
  title?: string;
  description: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex flex-col items-start gap-3 rounded-xl border border-critical/45 bg-critical/10 p-4"
    >
      <div className="flex items-center gap-2 text-critical">
        <AlertTriangle className="h-4 w-4 shrink-0" />
        <span className="font-heading text-sm font-semibold">{title}</span>
      </div>
      <p className="text-xs text-text/95">{description}</p>
      {onRetry && (
        <Button
          variant="secondary"
          size="sm"
          icon={<RefreshCw className="h-3.5 w-3.5" />}
          onClick={onRetry}
        >
          Retry
        </Button>
      )}
    </div>
  );
}

export function OfflineState({ onRetry }: { onRetry?: () => void }) {
  return (
    <div
      role="status"
      className="flex flex-col items-start gap-3 rounded-xl border border-line bg-surface p-4"
    >
      <div className="flex items-center gap-2 text-medium">
        <WifiOff className="h-4 w-4 shrink-0" />
        <span className="font-heading text-sm font-semibold text-text">
          You are offline
        </span>
      </div>
      <p className="text-xs text-muted">
        Reconnect to load or analyse footage. Cached sample pages remain viewable once loaded.
      </p>
      {onRetry && (
        <Button
          variant="secondary"
          size="sm"
          icon={<RefreshCw className="h-3.5 w-3.5" />}
          onClick={onRetry}
        >
          Reconnect
        </Button>
      )}
    </div>
  );
}

export function QuotaReachedState({
  used,
  limit,
  onUseQuickMode,
}: {
  used: number;
  limit: number;
  onUseQuickMode?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex flex-col items-start gap-2.5 rounded-xl border border-critical/45 bg-critical/10 p-4 text-xs"
    >
      <div className="flex items-center gap-2 font-semibold text-critical">
        <Gauge className="h-4 w-4 shrink-0" />
        <span>Daily free limit reached</span>
      </div>
      <p className="text-muted">
        {used} of {limit} daily requests used; resets at midnight Pacific.
      </p>
      {onUseQuickMode && (
        <Button variant="secondary" size="sm" onClick={onUseQuickMode}>
          Use Quick mode
        </Button>
      )}
    </div>
  );
}
