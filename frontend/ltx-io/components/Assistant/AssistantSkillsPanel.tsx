/** OSM: the assistant's skills - instructions it loads when a task matches - shown under the header. */

import { Button } from "@ds/Button/Button";
import { Text } from "@ds/Text/Text";
import { useEffect, useState } from "react";

import { ApiClient } from "@/lib/api-client";
import {
  type AssistantSkill, type SkillForm, emptySkillForm, skillForm, skillRequest, skillStatus,
} from "./assistant-skills";
import limitStyles from "./AssistantLimitsPanel.module.scss";
import { AssistantNotesSettings } from "./AssistantNotesSettings";
import styles from "./AssistantSkillsPanel.module.scss";

type Editing = { id: string | null; form: SkillForm; savedProject: string } | null;

export function AssistantSkillsPanel({ workspaceProjectId, workspaceProjectName }: {
  workspaceProjectId: string | null;
  workspaceProjectName: string | null;
}) {
  const [skills, setSkills] = useState<AssistantSkill[] | null>(null);
  const [folder, setFolder] = useState("");
  const [editing, setEditing] = useState<Editing>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    const result = await ApiClient.listAssistantSkills();
    if (result.ok) {
      setSkills(result.data.skills);
      setFolder(result.data.folder);
    } else setMessage(result.error.message);
  };

  useEffect(() => {
    void load();
  }, []);

  const replace = (saved: AssistantSkill) =>
    setSkills((current) => {
      const rest = (current ?? []).filter((skill) => skill.id !== saved.id);
      return [...rest, saved].sort((a, b) => a.id.localeCompare(b.id));
    });

  const save = async () => {
    if (!editing) return;
    setBusy(true);
    const body = skillRequest(editing.form, workspaceProjectId, editing.savedProject);
    const result = editing.id === null
      ? await ApiClient.createAssistantSkill(body)
      : await ApiClient.updateAssistantSkill(editing.id, body);
    setBusy(false);
    if (result.ok) {
      replace(result.data);
      setEditing(null);
      setMessage(`Saved "${result.data.name}". The next message can use it.`);
    } else setMessage(result.error.message);
  };

  const toggle = async (skill: AssistantSkill) => {
    setBusy(true);
    const result = await ApiClient.updateAssistantSkill(skill.id, {
      name: skill.name, description: skill.description, body: skill.body,
      enabled: skill.enabled === false, project: skill.project ?? "",
    });
    setBusy(false);
    if (result.ok) replace(result.data);
    else setMessage(result.error.message);
  };

  const remove = async (skill: AssistantSkill) => {
    const note = skill.builtin ? " Restore built-in skills brings it back." : " This cannot be undone.";
    if (!window.confirm(`Delete the skill "${skill.name}"?${note}`)) return;
    setBusy(true);
    const result = await ApiClient.deleteAssistantSkill(skill.id);
    setBusy(false);
    if (result.ok) {
      setSkills((current) => (current ?? []).filter((item) => item.id !== skill.id));
      if (editing?.id === skill.id) setEditing(null);
    } else setMessage(result.error.message);
  };

  const restore = async () => {
    setBusy(true);
    const result = await ApiClient.restoreAssistantSkills();
    setBusy(false);
    if (result.ok) {
      setSkills(result.data.skills);
      setMessage(result.data.restored.length
        ? `Restored ${result.data.restored.length} built-in skill(s).`
        : "All built-in skills are already here. Edited ones are left as they are.");
    } else setMessage(result.error.message);
  };

  if (skills === null) {
    return <div className={limitStyles.panel}><Text size="sm">{message ?? "Loading skills…"}</Text></div>;
  }

  if (editing) {
    const { form } = editing;
    const set = (change: Partial<SkillForm>) => setEditing({ ...editing, form: { ...form, ...change } });
    return (
      <div className={limitStyles.panel}>
        <label className={styles.field}>
          <span>Name</span>
          <input className={limitStyles.input} value={form.name} maxLength={80}
            onChange={(event) => set({ name: event.target.value })} />
        </label>
        <label className={styles.field}>
          <span>When to use it <span className={limitStyles.unit}>the assistant reads this to decide</span></span>
          <input className={limitStyles.input} value={form.description} maxLength={400}
            placeholder="e.g. Writing prompts for SALT & NEON shots."
            onChange={(event) => set({ description: event.target.value })} />
        </label>
        <label className={styles.field}>
          <span>Instructions</span>
          <textarea className={`${limitStyles.input} ${styles.body}`} value={form.body}
            onChange={(event) => set({ body: event.target.value })} />
        </label>
        <label className={limitStyles.check}>
          <input type="checkbox" checked={form.enabled} onChange={(event) => set({ enabled: event.target.checked })} />
          On
        </label>
        <label className={styles.field}>
          <span>Use in</span>
          <select className={limitStyles.input} value={form.scope}
            onChange={(event) => set({ scope: event.target.value === "project" ? "project" : "all" })}>
            <option value="all">All projects</option>
            {(workspaceProjectId || editing.savedProject) && (
              <option value="project">
                {workspaceProjectId ? `This project only (${workspaceProjectName ?? "open project"})` : "Its project only"}
              </option>
            )}
          </select>
        </label>
        <div className={limitStyles.actions}>
          <Button appearance="neutral" hierarchy="primary" size="sm" label="Save" disabled={busy} onClick={() => void save()} />
          <Button appearance="neutral" hierarchy="secondary" size="sm" label="Cancel" disabled={busy} onClick={() => setEditing(null)} />
        </div>
        {message && <Text size="sm" className={limitStyles.message}>{message}</Text>}
      </div>
    );
  }

  return (
    <div className={limitStyles.panel}>
      <AssistantNotesSettings />
      <span className={styles.name}>Skills</span>
      <Text size="sm" className={limitStyles.note}>
        Skills are instructions the assistant loads when a request matches. The files are in {folder}.
      </Text>
      <ul className={styles.list}>
        {skills.map((skill) => (
          <li key={skill.id} className={styles.item}>
            <input type="checkbox" aria-label={`Use ${skill.name}`} checked={skill.enabled !== false && !skill.error}
              disabled={busy || Boolean(skill.error)} onChange={() => void toggle(skill)} />
            <div className={styles.itemText}>
              <span className={styles.name}>{skill.name}</span>
              <span className={limitStyles.unit}>{skillStatus(skill, workspaceProjectId)}</span>
            </div>
            <Button appearance="neutral" hierarchy="plain" size="sm" label="Edit" disabled={busy}
              onClick={() => setEditing({ id: skill.id, form: skillForm(skill), savedProject: skill.project ?? "" })} />
            <Button appearance="neutral" hierarchy="plain" size="sm" label="Delete" disabled={busy}
              onClick={() => void remove(skill)} />
          </li>
        ))}
        {skills.length === 0 && <Text size="sm" className={limitStyles.note}>No skills yet.</Text>}
      </ul>
      <div className={limitStyles.actions}>
        <Button appearance="neutral" hierarchy="primary" size="sm" label="New skill" disabled={busy}
          onClick={() => setEditing({ id: null, form: emptySkillForm(), savedProject: "" })} />
        <Button appearance="neutral" hierarchy="secondary" size="sm" label="Restore built-in skills" disabled={busy}
          onClick={() => void restore()} />
        <Button appearance="neutral" hierarchy="secondary" size="sm" label="Reload" disabled={busy}
          onClick={() => void load()} />
      </div>
      {message && <Text size="sm" className={limitStyles.message}>{message}</Text>}
    </div>
  );
}
