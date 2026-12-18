/** OSM: the assistant window's limits and the Compact button, shown under the header. */

import { Button } from "@ds/Button/Button";
import { Text } from "@ds/Text/Text";
import { useEffect, useState } from "react";

import { ApiClient } from "@/lib/api-client";
import { type AssistantLimits, type LimitKey, limitRows, limitsRequest } from "./assistant-limits";
import styles from "./AssistantLimitsPanel.module.scss";

export function AssistantLimitsPanel({
  chatId,
  canCompact,
  onCompacted,
}: {
  chatId: string | null;
  canCompact: boolean;
  onCompacted: () => void;
}) {
  const [limits, setLimits] = useState<AssistantLimits | null>(null);
  const [typed, setTyped] = useState<Partial<Record<LimitKey, string>>>({});
  const [autoCompact, setAutoCompact] = useState(false);
  const [steer, setSteer] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const show = (next: AssistantLimits) => {
    setLimits(next);
    setAutoCompact(next.auto_compact);
    setSteer(next.steer ?? false);
    setTyped(Object.fromEntries(limitRows(next).filter((row) => row.changed).map((row) => [row.key, String(row.value)])));
  };

  useEffect(() => {
    void ApiClient.getAssistantLimits().then((result) => {
      if (result.ok) show(result.data);
      else setMessage(result.error.message);
    });
  }, []);

  const save = async (body: Parameters<typeof ApiClient.setAssistantLimits>[0]) => {
    setBusy(true);
    const result = await ApiClient.setAssistantLimits(body);
    setBusy(false);
    if (result.ok) {
      show(result.data);
      setMessage("Saved. The next message uses these limits.");
    } else setMessage(result.error.message);
  };

  const compact = async () => {
    if (!chatId) return;
    setBusy(true);
    setMessage("Writing a summary of this chat…");
    const result = await ApiClient.compactAssistantConversation(chatId);
    setBusy(false);
    if (result.ok) {
      const { before_bytes, after_bytes, summary } = result.data;
      setMessage(`Compacted from ${Math.round(before_bytes / 1000)} KB to ${Math.round(after_bytes / 1000)} KB. Summary: ${summary}`);
      onCompacted();
    } else setMessage(result.error.message);
  };

  if (limits === null) {
    return <div className={styles.panel}><Text size="sm">{message ?? "Loading limits…"}</Text></div>;
  }
  const context = limits.server_context_tokens;
  return (
    <div className={styles.panel}>
      <Text size="sm" className={styles.note}>
        {limits.provider === "server" && context
          ? `The server loaded the model with ${context.toLocaleString()} tokens of context. Leave a field blank for its default.`
          : "Leave a field blank for its default."}
      </Text>
      {limitRows(limits).map((row) => (
        <label key={row.key} className={styles.row}>
          <span className={styles.label}>{row.label}<span className={styles.unit}>{row.unit}</span></span>
          <input
            className={styles.input}
            type="number"
            min={row.min}
            max={row.max}
            placeholder={`Auto (${row.defaultValue})`}
            value={typed[row.key] ?? ""}
            onChange={(event) => setTyped((current) => ({ ...current, [row.key]: event.target.value }))}
          />
        </label>
      ))}
      <label className={styles.check}>
        <input type="checkbox" checked={autoCompact} onChange={(event) => setAutoCompact(event.target.checked)} />
        Compact on its own when the chat nears its history limit
      </label>
      <label className={styles.check}>
        <input type="checkbox" checked={steer} onChange={(event) => setSteer(event.target.checked)} />
        Keep chatting while videos generate (LM Studio and Gemini; a new message stops the wait, the videos keep going)
      </label>
      <div className={styles.actions}>
        <Button appearance="neutral" hierarchy="primary" size="sm" label="Save" disabled={busy}
          onClick={() => void save(limitsRequest(typed, { autoCompact, steer }))} />
        <Button appearance="neutral" hierarchy="secondary" size="sm" label="Reset" disabled={busy}
          onClick={() => void save({ auto_compact: false, steer: false })} />
        <Button appearance="neutral" hierarchy="secondary" size="sm" label="Compact this chat"
          disabled={busy || !canCompact || !chatId} onClick={() => void compact()} />
      </div>
      {message && <Text size="sm" className={styles.message}>{message}</Text>}
    </div>
  );
}
