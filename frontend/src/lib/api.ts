import type { components } from "./api-types";

export type HealthResponse = components["schemas"]["HealthResponse"] & {
  rpm_limit?: number;
  rpd_limit?: number;
  requests_used_today?: number;
  requests_remaining_today?: number;
  daily_limit_reached?: boolean;
};
export type SessionInfo = components["schemas"]["SessionInfo"];
export type SessionSummaryResponse = components["schemas"]["SessionSummaryResponse"] & {
  is_sample?: boolean;
};
export type FrameItem = components["schemas"]["FrameItem"];
export type DetectionItem = components["schemas"]["DetectionItem"];
export type AlertItem = components["schemas"]["AlertItem"];
export type EventItem = components["schemas"]["EventItem"];
export type TelemetryPoint = components["schemas"]["TelemetryPoint"];
export type AckResponse = components["schemas"]["AckResponse"];
export type AskResponse = components["schemas"]["AskResponse"];
export type ChatInfo = components["schemas"]["ChatInfo"];
export type ChatMessageItem = components["schemas"]["ChatMessageItem"];
export type FactItem = components["schemas"]["FactItem"];
export type UploadAcceptedResponse = components["schemas"]["UploadAcceptedResponse"];
export type ScenarioUploadResponse = components["schemas"]["ScenarioUploadResponse"];

export interface JobEventPayload {
  job_id: string;
  session_id: string;
  status: string;
  stage: string;
  frames_done: number;
  total_frames: number;
  elapsed_s: number;
  error_message?: string | null;
}

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/+$/, "") || "http://localhost:8000";

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    credentials: "include",
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>("/health");
}

export function fetchSessions(): Promise<SessionInfo[]> {
  return apiFetch<SessionInfo[]>("/sessions");
}

export function deleteSession(sessionId: string): Promise<{ deleted: boolean }> {
  return apiFetch<{ deleted: boolean }>(
    `/sessions/${encodeURIComponent(sessionId)}`,
    { method: "DELETE" }
  );
}

export function fetchSummary(sessionId: string): Promise<SessionSummaryResponse> {
  return apiFetch<SessionSummaryResponse>(
    `/sessions/${encodeURIComponent(sessionId)}/summary`
  );
}

export function fetchFrames(sessionId: string, q?: string): Promise<FrameItem[]> {
  const params = new URLSearchParams();
  if (q && q.trim()) params.set("q", q.trim());
  const qs = params.toString();
  return apiFetch<FrameItem[]>(
    `/sessions/${encodeURIComponent(sessionId)}/frames${qs ? `?${qs}` : ""}`
  );
}

export function fetchDetections(sessionId: string): Promise<DetectionItem[]> {
  return apiFetch<DetectionItem[]>(
    `/sessions/${encodeURIComponent(sessionId)}/detections`
  );
}

export function fetchAlerts(sessionId: string, severity?: string): Promise<AlertItem[]> {
  const params = new URLSearchParams();
  if (severity && severity !== "all") params.set("severity", severity);
  const qs = params.toString();
  return apiFetch<AlertItem[]>(
    `/sessions/${encodeURIComponent(sessionId)}/alerts${qs ? `?${qs}` : ""}`
  );
}

export function fetchEvents(sessionId: string): Promise<EventItem[]> {
  return apiFetch<EventItem[]>(
    `/sessions/${encodeURIComponent(sessionId)}/events`
  );
}

export function ackAlert(
  alertId: string,
  sessionId: string,
  acknowledged: boolean
): Promise<AckResponse> {
  return apiFetch<AckResponse>(`/alerts/${encodeURIComponent(alertId)}/ack`, {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId, acknowledged }),
  });
}

export function frameImageUrl(sessionId: string, frameId: string): string {
  return `${API_BASE}/frames/${encodeURIComponent(sessionId)}/${encodeURIComponent(frameId)}/image`;
}

export function fetchTelemetry(sessionId: string): Promise<TelemetryPoint[]> {
  return apiFetch<TelemetryPoint[]>(
    `/sessions/${encodeURIComponent(sessionId)}/telemetry`
  );
}

export function askQuestion(
  sessionId: string,
  question: string,
  chatId?: string | null
): Promise<AskResponse> {
  return apiFetch<AskResponse>(
    `/sessions/${encodeURIComponent(sessionId)}/ask`,
    {
      method: "POST",
      body: JSON.stringify({ question, chat_id: chatId || null }),
    }
  );
}

export function fetchChats(sessionId: string): Promise<ChatInfo[]> {
  return apiFetch<ChatInfo[]>(
    `/sessions/${encodeURIComponent(sessionId)}/chats`
  );
}

export function createChat(sessionId: string, title?: string): Promise<ChatInfo> {
  return apiFetch<ChatInfo>(
    `/sessions/${encodeURIComponent(sessionId)}/chats`,
    {
      method: "POST",
      body: JSON.stringify({ title: title ?? null }),
    }
  );
}

export function fetchChatMessages(chatId: string): Promise<ChatMessageItem[]> {
  return apiFetch<ChatMessageItem[]>(
    `/chats/${encodeURIComponent(chatId)}/messages`
  );
}

export function patchChat(
  chatId: string,
  patch: { title?: string; pinned?: boolean }
): Promise<ChatInfo> {
  return apiFetch<ChatInfo>(`/chats/${encodeURIComponent(chatId)}`, {
    method: "PATCH",
    body: JSON.stringify(patch),
  });
}

export function deleteChat(chatId: string): Promise<{ deleted: boolean }> {
  return apiFetch<{ deleted: boolean }>(`/chats/${encodeURIComponent(chatId)}`, {
    method: "DELETE",
  });
}

export function clearSessionChats(sessionId: string): Promise<{ cleared: boolean }> {
  return apiFetch<{ cleared: boolean }>(
    `/sessions/${encodeURIComponent(sessionId)}/chats`,
    { method: "DELETE" }
  );
}

export function chatExportUrl(chatId: string): string {
  return `${API_BASE}/chats/${encodeURIComponent(chatId)}/export`;
}

export function fetchFacts(sessionId: string): Promise<FactItem[]> {
  return apiFetch<FactItem[]>(
    `/sessions/${encodeURIComponent(sessionId)}/facts`
  );
}

export function deleteFact(factId: number): Promise<{ deleted: boolean }> {
  return apiFetch<{ deleted: boolean }>(`/facts/${factId}`, {
    method: "DELETE",
  });
}

export function clearSessionFacts(sessionId: string): Promise<{ cleared: boolean }> {
  return apiFetch<{ cleared: boolean }>(
    `/sessions/${encodeURIComponent(sessionId)}/facts`,
    { method: "DELETE" }
  );
}

export async function uploadVideo(
  file: File,
  mode: "auto" | "basic",
  sessionId?: string
): Promise<UploadAcceptedResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("mode", mode);
  if (sessionId && sessionId.trim()) {
    form.append("session_id", sessionId.trim());
  }
  const res = await fetch(`${API_BASE}/uploads/video`, {
    method: "POST",
    credentials: "include",
    body: form,
  });
  if (!res.ok) {
    let detail = `Upload failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return (await res.json()) as UploadAcceptedResponse;
}

export function jobEventsUrl(jobId: string): string {
  return `${API_BASE}/jobs/${encodeURIComponent(jobId)}/events`;
}

export function fetchJobStatus(jobId: string): Promise<JobEventPayload> {
  return apiFetch<JobEventPayload>(`/jobs/${encodeURIComponent(jobId)}`);
}

export function cancelJob(jobId: string): Promise<{ job_id: string; cancelled: boolean }> {
  return apiFetch<{ job_id: string; cancelled: boolean }>(
    `/jobs/${encodeURIComponent(jobId)}/cancel`,
    { method: "POST" }
  );
}

export function uploadScenario(
  scenarioJson: string,
  sessionId?: string
): Promise<ScenarioUploadResponse> {
  return apiFetch<ScenarioUploadResponse>("/uploads/scenario", {
    method: "POST",
    body: JSON.stringify({
      scenario_json: scenarioJson,
      session_id: sessionId?.trim() || null,
    }),
  });
}

export function formatClock(ts?: string | null): string {
  if (!ts) return "--:--:--";
  const match = ts.match(/T(\d{2}:\d{2}:\d{2})/);
  if (match) return match[1];
  const shortMatch = ts.match(/(\d{2}:\d{2}:\d{2})/);
  return shortMatch ? shortMatch[1] : ts;
}

export function cleanZoneLabel(zone?: string | null): string {
  if (!zone || zone.trim().toLowerCase() === "unknown") {
    return "monitored area";
  }
  return zone.replace(/_/g, " ");
}

const WARNING_LABELS: Record<string, { title: string; detail: string }> = {
  unconfirmed_hazard: {
    title: "Unconfirmed hazard",
    detail: "Single-frame fire or smoke signal was not confirmed on adjacent frames.",
  },
  vlm_unavailable: {
    title: "AI vision unavailable",
    detail: "Detailed vision analysis did not run on this frame.",
  },
  cache_miss: {
    title: "AI vision unavailable",
    detail: "Detailed vision analysis did not run on this frame.",
  },
  hazard_downgraded_fog: {
    title: "Fog or glare downgraded",
    detail: "Possible fire or smoke signal was downgraded due to fog, mist, or headlight glare.",
  },
};

export function humanizeWarning(code: string): { code: string; title: string; detail: string } {
  const key = code.trim().toLowerCase().replace(/\s+/g, "_");
  const known = WARNING_LABELS[key];
  if (known) return { code: key, ...known };
  if (
    key.includes("cache") ||
    key.includes("timeout") ||
    key.includes("bad_json") ||
    key.includes("empty_response") ||
    key.startsWith("http_") ||
    key.includes("unavailable") ||
    key.includes("error")
  ) {
    return { code: "analysis_unavailable", ...WARNING_LABELS.vlm_unavailable };
  }
  return {
    code: key,
    title: key.replace(/_/g, " "),
    detail: "Flagged during automated frame analysis.",
  };
}
