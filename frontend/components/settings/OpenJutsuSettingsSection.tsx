/** OSM: Settings > GPU > Character Swap. Where the user's OpenJutsu app listens. */
import { useEffect, useState } from "react";

import { Button } from "@/ds/Button/Button";
import { useAppSettings } from "@/contexts/AppSettingsContext";
import { ApiClient } from "../../lib/api-client";
import { SettingsHint, SettingsSubsection } from "./SettingsContent";
import contentStyles from "./SettingsContent.module.scss";
import styles from "./GpuMonitorSection.module.scss";

export function OpenJutsuSettingsSection() {
  const { settings, updateSettings } = useAppSettings();
  const [draft, setDraft] = useState(settings.openjutsuUrl);
  const [comfyDraft, setComfyDraft] = useState(settings.comfyuiUrl);
  const [check, setCheck] = useState<string | null>(null);

  useEffect(() => setDraft(settings.openjutsuUrl), [settings.openjutsuUrl]);
  useEffect(() => setComfyDraft(settings.comfyuiUrl), [settings.comfyuiUrl]);

  const saveComfy = () => {
    const url = comfyDraft.trim();
    if (url && url !== settings.comfyuiUrl) updateSettings({ comfyuiUrl: url });
  };

  const save = () => {
    const url = draft.trim();
    if (url && url !== settings.openjutsuUrl) updateSettings({ openjutsuUrl: url });
  };

  const test = async () => {
    save();
    setCheck("Checking…");
    const result = await ApiClient.getOpenJutsuStatus();
    if (!result.ok) setCheck(`Could not check: ${result.error.message}`);
    else setCheck(result.data.reachable ? "OpenJutsu is ready." : result.data.error ?? "OpenJutsu is not reachable.");
  };

  return (
    <SettingsSubsection
      title="Character Swap (OpenJutsu)"
      description="Character Swap sends its jobs to your local OpenJutsu app, which runs them in ComfyUI on the same GPUs. OSM frees its own GPU memory before each swap."
      descriptionClassName={contentStyles.apiKeysDescriptionLine}
      descriptionSize="sm"
    >
      <div className={styles.urlRow}>
        <input
          className={styles.urlInput}
          aria-label="OpenJutsu address"
          value={draft}
          maxLength={200}
          placeholder="http://127.0.0.1:5190"
          onChange={(event) => setDraft(event.target.value)}
          onBlur={save}
        />
        <Button appearance="neutral" hierarchy="secondary" size="sm" label="Check" onClick={() => void test()} />
      </div>
      {check ? <SettingsHint>{check}</SettingsHint> : null}
      <div className={styles.urlRow}>
        <input
          className={styles.urlInput}
          aria-label="ComfyUI address"
          value={comfyDraft}
          maxLength={200}
          placeholder="http://127.0.0.1:8188"
          onChange={(event) => setComfyDraft(event.target.value)}
          onBlur={saveComfy}
        />
      </div>
      <div className={styles.urlRow}>
        <select
          className={styles.urlInput}
          aria-label="Visual describer"
          value={settings.openjutsuDescriber}
          onChange={(event) => updateSettings({ openjutsuDescriber: event.target.value === "small" ? "small" : "default" })}
        >
          <option value="default">Describer: OpenJutsu's default (Qwen3-VL 8B, on your other PC when set up)</option>
          <option value="small">Describer: Qwen3-VL 4B on this PC</option>
        </select>
      </div>
      <SettingsHint>
        The describer looks at the photo and video and writes the swap prompt. Use Qwen3-VL 4B on this PC when the
        other PC is busy or off; it runs on the cards OSM has already freed.
      </SettingsHint>
      <SettingsHint>
        The ComfyUI behind OpenJutsu. After each swap OSM asks it to unload its models, so both cards are free
        for OSM again.
      </SettingsHint>
    </SettingsSubsection>
  );
}
