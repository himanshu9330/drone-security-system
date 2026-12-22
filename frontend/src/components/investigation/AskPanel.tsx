"use client";

import React, { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AnimatePresence, motion } from "motion/react";
import {
  Download,
  Loader2,
  MessageSquare,
  Pin,
  PinOff,
  Plus,
  Send,
  Sparkles,
  Trash2,
  X,
  Edit3,
  Check,
} from "lucide-react";
import {
  askQuestion,
  chatExportUrl,
  clearSessionChats,
  clearSessionFacts,
  createChat,
  deleteChat,
  deleteFact,
  fetchChatMessages,
  fetchChats,
  fetchFacts,
  formatClock,
  frameImageUrl,
  patchChat,
  type AskResponse,
} from "@/lib/api";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/ui/StateBox";
import { Tabs } from "@/components/ui/Tabs";
import { useToast } from "@/components/ui/Toast";

interface AskPanelProps {
  open: boolean;
  onClose: () => void;
  sessionId: string;
  hasImages: boolean;
  onJumpToFrame: (frameId: string) => void;
}

const EXAMPLE_QUESTIONS = [
  "What happened in the video?",
  "Any alerts?",
  "What was the person wearing?",
  "Did he have a bag?",
];

export function AskPanel({
  open,
  onClose,
  sessionId,
  hasImages,
  onJumpToFrame,
}: AskPanelProps) {
  const queryClient = useQueryClient();
  const { pushToast } = useToast();

  const [panelTab, setPanelTab] = useState("chat");
  const [selectedChatBySession, setSelectedChatBySession] = useState<Record<string, string | null>>({});
  const [questionInput, setQuestionInput] = useState("");
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameText, setRenameText] = useState("");
  const [lastAskMetaByChat, setLastAskMetaByChat] = useState<Record<string, AskResponse>>({});

  const chatsQuery = useQuery({
    queryKey: ["chats", sessionId],
    queryFn: () => fetchChats(sessionId),
    enabled: open && Boolean(sessionId),
  });

  const factsQuery = useQuery({
    queryKey: ["facts", sessionId],
    queryFn: () => fetchFacts(sessionId),
    enabled: open && Boolean(sessionId),
  });

  const chats = useMemo(() => chatsQuery.data ?? [], [chatsQuery.data]);
  const facts = useMemo(() => factsQuery.data ?? [], [factsQuery.data]);

  const activeChatId = useMemo(() => {
    const chosen = selectedChatBySession[sessionId];
    if (chosen && chats.some((c) => c.id === chosen)) return chosen;
    return chats[0]?.id ?? null;
  }, [selectedChatBySession, sessionId, chats]);

  const setActiveChatForSession = (cid: string | null) => {
    setSelectedChatBySession((prev) => ({ ...prev, [sessionId]: cid }));
  };

  const lastAskMeta = activeChatId ? lastAskMetaByChat[activeChatId] ?? null : null;

  const messagesQuery = useQuery({
    queryKey: ["chat-messages", activeChatId],
    queryFn: () => fetchChatMessages(activeChatId!),
    enabled: open && Boolean(activeChatId),
  });

  const messages = useMemo(() => messagesQuery.data ?? [], [messagesQuery.data]);
  const activeChat = chats.find((c) => c.id === activeChatId) ?? null;

  const askMutation = useMutation({
    mutationFn: (q: string) => askQuestion(sessionId, q, activeChatId),
    onSuccess: (res) => {
      setActiveChatForSession(res.chat_id);
      setLastAskMetaByChat((prev) => ({ ...prev, [res.chat_id]: res }));
      queryClient.invalidateQueries({ queryKey: ["chats", sessionId] });
      queryClient.invalidateQueries({ queryKey: ["chat-messages", res.chat_id] });
      queryClient.invalidateQueries({ queryKey: ["facts", sessionId] });
    },
    onError: (err: Error) => {
      pushToast(err.message || "Could not answer question", "error");
    },
  });

  const newChatMutation = useMutation({
    mutationFn: () => createChat(sessionId),
    onSuccess: (chat) => {
      setActiveChatForSession(chat.id);
      setPanelTab("chat");
      queryClient.invalidateQueries({ queryKey: ["chats", sessionId] });
    },
  });

  const patchChatMutation = useMutation({
    mutationFn: ({ chatId, patch }: { chatId: string; patch: { title?: string; pinned?: boolean } }) =>
      patchChat(chatId, patch),
    onSuccess: () => {
      setRenamingId(null);
      queryClient.invalidateQueries({ queryKey: ["chats", sessionId] });
    },
  });

  const deleteChatMutation = useMutation({
    mutationFn: (chatId: string) => deleteChat(chatId),
    onSuccess: (_, deletedId) => {
      if (activeChatId === deletedId) {
        setActiveChatForSession(null);
      }
      queryClient.invalidateQueries({ queryKey: ["chats", sessionId] });
      pushToast("Chat deleted", "success");
    },
  });

  const clearChatsMutation = useMutation({
    mutationFn: () => clearSessionChats(sessionId),
    onSuccess: () => {
      setActiveChatForSession(null);
      queryClient.invalidateQueries({ queryKey: ["chats", sessionId] });
      pushToast("All chats cleared", "success");
    },
  });

  const deleteFactMutation = useMutation({
    mutationFn: (factId: number) => deleteFact(factId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["facts", sessionId] });
    },
  });

  const clearFactsMutation = useMutation({
    mutationFn: () => clearSessionFacts(sessionId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["facts", sessionId] });
      pushToast("Remembered facts cleared", "success");
    },
  });

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const q = questionInput.trim();
    if (!q || askMutation.isPending) return;
    setQuestionInput("");
    askMutation.mutate(q);
  };

  return (
    <AnimatePresence>
      {open && (
        <>
          {/* Backdrop */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
            className="fixed inset-0 z-40 bg-black/60 backdrop-blur-[1px]"
          />

          {/* Slide-over (desktop) / Bottom sheet (mobile) */}
          <motion.div
            role="dialog"
            aria-label="Ask DroneGuard"
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", stiffness: 360, damping: 36 }}
            className="fixed inset-x-0 bottom-0 top-12 z-50 flex flex-col border-t border-line bg-panel shadow-2xl sm:inset-x-auto sm:top-0 sm:right-0 sm:w-[460px] sm:border-t-0 sm:border-l"
          >
            {/* Header */}
            <div className="flex items-center justify-between border-b border-line px-4 py-3">
              <div className="flex items-center gap-2">
                <MessageSquare className="h-4 w-4 text-sodium" />
                <h2 className="font-heading text-base font-bold">Ask DroneGuard</h2>
              </div>
              <div className="flex items-center gap-2">
                <Button
                  variant="ghost"
                  size="sm"
                  icon={<Plus className="h-3.5 w-3.5" />}
                  onClick={() => newChatMutation.mutate()}
                  disabled={newChatMutation.isPending}
                >
                  New
                </Button>
                <button
                  type="button"
                  onClick={onClose}
                  aria-label="Close Ask panel"
                  className="rounded-md p-1 text-text-muted hover:bg-elevated hover:text-text-primary"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            {/* Sub-tabs: Chat vs History & Facts */}
            <div className="border-b border-line px-4 py-2">
              <Tabs
                layoutId="ask-panel-tabs"
                activeId={panelTab}
                onChange={setPanelTab}
                items={[
                  { id: "chat", label: "Conversation", count: messages.length },
                  {
                    id: "manage",
                    label: "Chats & Facts",
                    count: chats.length + facts.length,
                  },
                ]}
              />
            </div>

            {panelTab === "chat" ? (
              <>
                {/* Active chat toolbar */}
                {activeChat && (
                  <div className="flex items-center justify-between gap-2 border-b border-line bg-ink/40 px-4 py-2 text-xs">
                    <span className="truncate font-medium text-text-primary">
                      {activeChat.title}
                    </span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <a
                        href={chatExportUrl(activeChat.id)}
                        download={`${activeChat.id}.md`}
                        className="inline-flex items-center gap-1 rounded border border-line bg-panel px-2 py-1 text-[11px] text-text-muted hover:text-text-primary"
                      >
                        <Download className="h-3 w-3" />
                        Export MD
                      </a>
                    </div>
                  </div>
                )}

                {/* Messages */}
                <div className="flex-1 overflow-y-auto p-4 space-y-4">
                  {messages.length === 0 && !askMutation.isPending && (
                    <div className="space-y-3">
                      <p className="text-xs text-text-muted">
                        Answers are grounded strictly in session <span className="font-mono text-text-primary">{sessionId}</span> records.
                      </p>
                      <div className="grid gap-2">
                        {EXAMPLE_QUESTIONS.map((q) => (
                          <button
                            key={q}
                            type="button"
                            onClick={() => askMutation.mutate(q)}
                            className="flex items-center gap-2 rounded-md border border-line bg-elevated/50 px-3 py-2 text-left text-xs text-text-primary hover:border-sodium/60 transition-colors"
                          >
                            <Sparkles className="h-3.5 w-3.5 shrink-0 text-sodium" />
                            <span>{q}</span>
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  {messages.map((m, idx) => {
                    const isUser = m.role === "user";
                    const cited = m.cited_frames ?? [];
                    const isLatestAssistant =
                      !isUser && idx === messages.length - 1 && lastAskMeta;
                    const showRewrite =
                      isLatestAssistant &&
                      lastAskMeta.rewritten_question &&
                      lastAskMeta.original_question &&
                      lastAskMeta.rewritten_question.toLowerCase() !==
                        lastAskMeta.original_question.toLowerCase();

                    return (
                      <div
                        key={m.id}
                        className={`flex flex-col gap-1.5 ${
                          isUser ? "items-end" : "items-start"
                        }`}
                      >
                        <div
                          className={`max-w-[92%] rounded-lg px-3.5 py-2.5 text-sm leading-relaxed ${
                            isUser
                              ? "bg-sodium text-ink font-medium"
                              : "border border-line bg-elevated/60 text-text-primary"
                          }`}
                        >
                          {showRewrite && (
                            <div className="mb-1.5 text-[11px] italic text-text-muted">
                              Understood as: {lastAskMeta.rewritten_question}
                            </div>
                          )}
                          <p className="whitespace-pre-wrap">{m.content}</p>

                          {!isUser && cited.length > 0 && (
                            <div className="mt-2.5 space-y-2 border-t border-line/70 pt-2">
                              <div className="flex flex-wrap items-center gap-1">
                                <span className="text-[11px] text-text-muted mr-1">
                                  Cited:
                                </span>
                                {cited.map((fid) => (
                                  <button
                                    key={fid}
                                    type="button"
                                    onClick={() => onJumpToFrame(fid)}
                                    className="rounded border border-line bg-ink px-1.5 py-0.5 font-mono text-[11px] text-sodium hover:border-sodium"
                                  >
                                    {fid}
                                  </button>
                                ))}
                              </div>

                              {hasImages && (
                                <div className="flex gap-1.5 overflow-x-auto">
                                  {cited.slice(0, 3).map((fid) => (
                                    <button
                                      key={fid}
                                      type="button"
                                      onClick={() => onJumpToFrame(fid)}
                                      className="group relative shrink-0 overflow-hidden rounded border border-line hover:border-sodium"
                                      title={`Jump to ${fid}`}
                                    >
                                      {/* eslint-disable-next-line @next/next/no-img-element */}
                                      <img
                                        src={frameImageUrl(sessionId, fid)}
                                        alt={`Cited frame ${fid}`}
                                        className="h-14 w-20 object-cover"
                                      />
                                      <span className="absolute bottom-0.5 left-0.5 rounded bg-ink/85 px-1 font-mono text-[10px] text-sodium">
                                        {fid}
                                      </span>
                                    </button>
                                  ))}
                                </div>
                              )}
                            </div>
                          )}
                        </div>

                        {!isUser && (
                          <span className="text-[11px] text-text-muted px-1">
                            {m.intent ? `${m.intent} · ` : ""}
                            {isLatestAssistant && lastAskMeta.used_llm
                              ? "Grounded AI rewrite"
                              : "Grounded DB answer"}
                          </span>
                        )}
                      </div>
                    );
                  })}

                  {messages.length > 0 && !askMutation.isPending && (
                    <div className="flex flex-wrap gap-1.5 pt-1">
                      {EXAMPLE_QUESTIONS.slice(0, 3).map((q) => (
                        <button
                          key={q}
                          type="button"
                          onClick={() => askMutation.mutate(q)}
                          className="rounded-full border border-line bg-raised/70 px-2.5 py-1 text-[11px] text-muted hover:border-accent/60 hover:text-text transition-colors"
                        >
                          {q}
                        </button>
                      ))}
                    </div>
                  )}

                  {askMutation.isPending && (
                    <div className="flex items-center gap-2 rounded-lg border border-line bg-elevated/40 px-3.5 py-2.5 text-xs text-text-muted">
                      <Loader2 className="h-4 w-4 animate-spin text-sodium" />
                      <span>Searching session records and generating grounded answer...</span>
                    </div>
                  )}
                </div>

                {/* Input bar */}
                <form
                  onSubmit={handleSubmit}
                  className="border-t border-line bg-ink/60 p-3 flex items-center gap-2"
                >
                  <input
                    type="text"
                    value={questionInput}
                    onChange={(e) => setQuestionInput(e.target.value)}
                    placeholder="Ask about people, vehicles, alerts, or times..."
                    aria-label="Ask a question about this session"
                    className="flex-1 rounded-md border border-line bg-panel px-3 py-2 text-sm text-text-primary placeholder:text-text-muted focus:border-sodium focus:outline-none"
                  />
                  <Button
                    type="submit"
                    variant="primary"
                    size="sm"
                    disabled={!questionInput.trim() || askMutation.isPending}
                    icon={<Send className="h-3.5 w-3.5" />}
                  >
                    Ask
                  </Button>
                </form>
              </>
            ) : (
              /* Chats & Facts Management */
              <div className="flex-1 overflow-y-auto p-4 space-y-6">
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between">
                    <h3 className="font-heading text-sm font-semibold uppercase tracking-wider text-text-muted">
                      Saved Chats ({chats.length})
                    </h3>
                    {chats.length > 0 && (
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => clearChatsMutation.mutate()}
                        disabled={clearChatsMutation.isPending}
                      >
                        Clear all
                      </Button>
                    )}
                  </div>

                  {chats.length === 0 ? (
                    <EmptyState
                      icon={<MessageSquare className="h-5 w-5" />}
                      title="No saved chats"
                      description="Ask a question in the Conversation tab to start a chat."
                    />
                  ) : (
                    <div className="space-y-2">
                      {chats.map((c) => {
                        const isActive = c.id === activeChatId;
                        const isRenaming = renamingId === c.id;
                        return (
                          <div
                            key={c.id}
                            className={`rounded-md border p-2.5 text-xs space-y-1.5 ${
                              isActive
                                ? "border-sodium bg-sodium/10"
                                : "border-line bg-elevated/40"
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              {isRenaming ? (
                                <div className="flex flex-1 items-center gap-1">
                                  <input
                                    type="text"
                                    value={renameText}
                                    onChange={(e) => setRenameText(e.target.value)}
                                    className="flex-1 rounded border border-line bg-ink px-2 py-1 text-xs text-text-primary focus:border-sodium focus:outline-none"
                                  />
                                  <button
                                    type="button"
                                    onClick={() =>
                                      patchChatMutation.mutate({
                                        chatId: c.id,
                                        patch: { title: renameText },
                                      })
                                    }
                                    aria-label="Save chat title"
                                    className="rounded p-1 text-ok hover:bg-elevated"
                                  >
                                    <Check className="h-3.5 w-3.5" />
                                  </button>
                                </div>
                              ) : (
                                <button
                                  type="button"
                                  onClick={() => {
                                    setActiveChatForSession(c.id);
                                    setPanelTab("chat");
                                  }}
                                  className="flex-1 text-left font-medium text-text-primary truncate hover:text-sodium"
                                >
                                  {c.pinned && (
                                    <Pin className="mr-1 inline h-3 w-3 text-sodium" />
                                  )}
                                  {c.title}
                                </button>
                              )}

                              <div className="flex items-center gap-1 shrink-0">
                                <button
                                  type="button"
                                  onClick={() =>
                                    patchChatMutation.mutate({
                                      chatId: c.id,
                                      patch: { pinned: !c.pinned },
                                    })
                                  }
                                  title={c.pinned ? "Unpin" : "Pin"}
                                  className="rounded p-1 text-text-muted hover:bg-elevated hover:text-text-primary"
                                >
                                  {c.pinned ? (
                                    <PinOff className="h-3.5 w-3.5 text-sodium" />
                                  ) : (
                                    <Pin className="h-3.5 w-3.5" />
                                  )}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => {
                                    setRenamingId(c.id);
                                    setRenameText(c.title);
                                  }}
                                  title="Rename"
                                  className="rounded p-1 text-text-muted hover:bg-elevated hover:text-text-primary"
                                >
                                  <Edit3 className="h-3.5 w-3.5" />
                                </button>
                                <button
                                  type="button"
                                  onClick={() => deleteChatMutation.mutate(c.id)}
                                  title="Delete chat"
                                  className="rounded p-1 text-text-muted hover:bg-elevated hover:text-critical"
                                >
                                  <Trash2 className="h-3.5 w-3.5" />
                                </button>
                              </div>
                            </div>
                            <div className="font-mono text-[11px] text-text-muted tabular-nums">
                              Updated {formatClock(c.updated_at)}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>

                <div className="space-y-2.5 border-t border-line pt-4">
                  <div className="flex items-center justify-between">
                    <h3 className="font-heading text-sm font-semibold uppercase tracking-wider text-text-muted">
                      Remembered Facts ({facts.length})
                    </h3>
                    {facts.length > 0 && (
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => clearFactsMutation.mutate()}
                        disabled={clearFactsMutation.isPending}
                      >
                        Forget all
                      </Button>
                    )}
                  </div>

                  {facts.length === 0 ? (
                    <p className="text-xs text-text-muted">
                      No remembered facts yet for this session. Facts are extracted automatically from grounded answers.
                    </p>
                  ) : (
                    <div className="space-y-2">
                      {facts.map((f) => (
                        <div
                          key={f.id}
                          className="rounded-md border border-line bg-elevated/40 p-2.5 text-xs space-y-1.5"
                        >
                          <div className="flex items-start justify-between gap-2">
                            <p className="text-text-primary">{f.value}</p>
                            <button
                              type="button"
                              onClick={() => deleteFactMutation.mutate(f.id)}
                              title="Delete fact"
                              className="rounded p-1 text-text-muted hover:bg-elevated hover:text-critical shrink-0"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </div>
                          {(f.evidence ?? []).length > 0 && (
                            <div className="flex flex-wrap gap-1">
                              {(f.evidence ?? []).map((fid) => (
                                <button
                                  key={fid}
                                  type="button"
                                  onClick={() => {
                                    onJumpToFrame(fid);
                                    onClose();
                                  }}
                                  className="rounded border border-line bg-ink px-1.5 py-0.5 font-mono text-[11px] text-sodium hover:border-sodium"
                                >
                                  {fid}
                                </button>
                              ))}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}
          </motion.div>
        </>
      )}
    </AnimatePresence>
  );
}
