/** OSM: Settings > Assistant > server. An OpenAI-compatible server (LM Studio...) here or on another PC. */
import { useEffect, useState } from "react";

import { useAppSettings } from "@/contexts/AppSettingsContext";
import { Button } from "@/ds/Button/Button";
import { ApiClient } from "@/lib/api-client";
import { normalizeAssistantServerUrl } from "@/lib/assistant-server";

import { SettingsHint } from "./SettingsContent";
import styles from "./AssistantServerSettings.module.scss";

const DEFAULT_SERVER_URL = "http://127.0.0.1:1234/v1";

export function AssistantServerSettings() {
  const { settings, selectAssistant, assistantSelectionPending: saving } = useAppSettings();
  const [url, setUrl] = useState(settings.assistantServerUrl || DEFAULT_SERVER_URL);
  const [apiKey, setApiKey] = useState("");
  const [models, setModels] = useState<string[]>(settings.assistantServerModel ? [settings.assistantServerModel] : []);
  const [model, setModel] = useState(settings.assistantServerModel);
  const [message, setMessage] = useState<{ text: string; warning: boolean } | null>(null);
  const [checking, setChecking] = useState(false);
  const inUse = settings.assistantProvider === "server";

  useEffect(() => {
    if (settings.assistantServerUrl) setUrl(settings.assistantServerUrl);
    if (settings.assistantServerModel) setModel(settings.assistantServerModel);
  }, [settings.assistantServerUrl, settings.assistantServerModel]);

  const check = async () => {
    setChecking(true);
    setMessage(null);
    const address = normalizeAssistantServerUrl(url);
    setUrl(address);
    const result = await ApiClient.listAssistantServerModels({ url: address });
    setChecking(false);
    if (!result.ok) {
      setMessage({ text: result.error.message, warning: true });
      return;
    }
    setModels(result.data.models);
    if (!result.data.models.includes(model)) setModel(result.data.models[0] ?? "");
    setMessage({
      text: result.data.models.length
        ? `Connected. ${result.data.models.length} model${result.data.models.length === 1 ? "" : "s"} available.`
        : "Connected, but the server has no model loaded. Load one in LM Studio, then check again.",
      warning: result.data.models.length === 0,
    });
  };

  const use = () => {
    setMessage(null);
    selectAssistant("server", undefined, { url, model, apiKey: apiKey ? apiKey : undefined })
      .then(() => {
        setApiKey("");
        setMessage({ text: `The assistant now uses ${model} on the server.`, warning: false });
      })
      .catch((err: Error) => setMessage({ text: err.message, warning: true }));
  };

  return (
    <div className={styles.block}>
      <SettingsHint>
        Assistant server: LM Studio or another OpenAI-compatible server, on this PC or another one. The
        model must support tool calling. {inUse ? "In use." : ""}
      </SettingsHint>
      <div className={styles.row}>
        <input
          className={styles.field}
          aria-label="Assistant server address"
          value={url}
          maxLength={500}
          placeholder={DEFAULT_SERVER_URL}
          onChange={(event) => setUrl(event.target.value)}
        />
        <Button
          appearance="neutral"
          hierarchy="secondary"
          size="sm"
          label={checking ? "Checking…" : "Check server"}
          disabled={checking || !url.trim()}
          onClick={() => void check()}
        />
      </div>
      <div className={styles.row}>
        <input
          className={styles.field}
          aria-label="Assistant server API key"
          type="password"
          value={apiKey}
          maxLength={500}
          placeholder={settings.hasAssistantServerApiKey ? "API key saved (type to replace)" : "API key (optional)"}
          onChange={(event) => setApiKey(event.target.value)}
        />
      </div>
      <div className={styles.row}>
        <select
          className={styles.field}
          aria-label="Assistant server model"
          value={model}
          disabled={models.length === 0}
          onChange={(event) => setModel(event.target.value)}
        >
          {models.length === 0 ? <option value="">Check the server to list its models</option> : null}
          {models.map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
        <Button
          appearance="neutral"
          hierarchy={inUse && model === settings.assistantServerModel ? "secondary" : "primary"}
          size="sm"
          label={inUse && model === settings.assistantServerModel ? "In use" : "Use this server"}
          disabled={saving || !model || !url.trim()}
          onClick={use}
        />
      </div>
      {message ? <SettingsHint variant={message.warning ? "warning" : undefined}>{message.text}</SettingsHint> : null}
    </div>
  );
}
