/** OSM: where the assistant's notes are (an Obsidian vault works) and whether it may change them. */

import { Button } from "@ds/Button/Button";
import { Text } from "@ds/Text/Text";
import { useEffect, useState } from "react";

import type { components } from "@/generated/backend-openapi";
import { ApiClient } from "@/lib/api-client";
import { canPickFolder, pickFolder } from "@/lib/desktop-folder-picker";
import limitStyles from "./AssistantLimitsPanel.module.scss";
import styles from "./AssistantSkillsPanel.module.scss";

type NotesSettings = components["schemas"]["AssistantNotesSettingsResponse"];

export function AssistantNotesSettings() {
  const [settings, setSettings] = useState<NotesSettings | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    void ApiClient.getAssistantNotesSettings().then((result) => {
      if (result.ok) setSettings(result.data);
      else setMessage(result.error.message);
    });
  }, []);

  const save = async (folder: string, allowWrite: boolean) => {
    setBusy(true);
    const result = await ApiClient.setAssistantNotesSettings({ folder, allow_write: allowWrite });
    setBusy(false);
    if (result.ok) {
      setSettings(result.data);
      setMessage(`Using ${result.data.effective_folder} (${result.data.note_count} notes).`);
    } else setMessage(result.error.message);
  };

  const browse = async () => {
    const picked = await pickFolder("Choose the notes folder or Obsidian vault");
    if (picked && settings) await save(picked, settings.allow_write ?? true);
  };

  if (settings === null) {
    return message ? <Text size="sm" className={limitStyles.message}>{message}</Text> : null;
  }
  const allowWrite = settings.allow_write ?? true;
  return (
    <div className={styles.notes}>
      <span className={styles.name}>Notes</span>
      <Text size="sm" className={limitStyles.note}>
        The assistant searches these notes (story bibles, characters, continuity) and reads only what a task needs.
        {" "}Folder: {settings.effective_folder}{settings.folder ? "" : " (default)"} · {settings.note_count} notes.
      </Text>
      <div className={limitStyles.actions}>
        <Button appearance="neutral" hierarchy="secondary" size="sm" label="Choose folder or Obsidian vault"
          disabled={busy || !canPickFolder()} onClick={() => void browse()} />
        {settings.folder && (
          <Button appearance="neutral" hierarchy="secondary" size="sm" label="Use the default folder" disabled={busy}
            onClick={() => void save("", allowWrite)} />
        )}
      </div>
      <label className={limitStyles.check}>
        <input type="checkbox" checked={allowWrite} disabled={busy}
          onChange={(event) => void save(settings.folder ?? "", event.target.checked)} />
        Let the assistant add to and change notes (the old text is kept in .osm-backups)
      </label>
      {message && <Text size="sm" className={limitStyles.message}>{message}</Text>}
    </div>
  );
}
