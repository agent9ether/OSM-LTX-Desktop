import { useEffect, useState } from "react";

import { useAppSettings } from "@/contexts/AppSettingsContext";

import { Badge } from "@/ds/Badge/Badge";
import { ApiClient, type ApiSuccessOf } from "../../lib/api-client";
import { SettingToggle } from "./SettingToggle";
import { SettingsHint, SettingsProgressBar, SettingsSubsection } from "./SettingsContent";
import contentStyles from "./SettingsContent.module.scss";
import styles from "./GpuMonitorSection.module.scss";

type GpuDevices = ApiSuccessOf<"getGpuDevices">;

const POLL_INTERVAL_MS = 2000;

function formatGb(mb: number): string {
  return `${(mb / 1024).toFixed(1)} GB`;
}

function roleLabel(role: GpuDevices["devices"][number]["app_role"], usedByApp: boolean): string {
  if (role === "video") return "Video model";
  if (role === "helper") return "Text encoder + decoders";
  return usedByApp ? "Used by OSM Desktop" : "Not used";
}

/** Live list of every NVIDIA card, marking the one OSM Desktop runs on. Polls only while shown. */
export function GpuMonitorSection({ active }: { active: boolean }) {
  const { settings, updateSettings } = useAppSettings();
  const [data, setData] = useState<GpuDevices | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    const poll = async () => {
      const result = await ApiClient.getGpuDevices();
      if (cancelled) return;
      if (result.ok) {
        setData(result.data);
        setError(null);
      } else {
        setError(result.error.message);
      }
    };
    void poll();
    const interval = setInterval(() => void poll(), POLL_INTERVAL_MS);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [active]);

  return (
    <SettingsSubsection
      title="GPU Monitoring"
      description="Every NVIDIA GPU in this computer, refreshed every 2 seconds. Highlighted cards are the ones OSM Desktop runs models on."
      descriptionClassName={contentStyles.apiKeysDescriptionLine}
      descriptionSize="sm"
    >
      {data?.helper_available || !settings.useHelperGpu ? (
        <div className={styles.split}>
          <SettingToggle
            rowLayout="preference"
            title="Use the second GPU"
            description="Runs the text encoder and decoders on a second big card so the video model stays loaded on the first one (much faster repeat generations). Turn it off to run everything on one card and leave the other free for other programs. Applies right away when nothing is generating, otherwise at the next generation."
            enabled={settings.useHelperGpu}
            onToggle={() => updateSettings({ useHelperGpu: !settings.useHelperGpu })}
          />
          {!data?.helper_available && !settings.useHelperGpu ? (
            <SettingsHint>No second card with at least 20 GB is visible to OSM Desktop.</SettingsHint>
          ) : null}
        </div>
      ) : null}
      {error && !data ? <p className={styles.empty}>Couldn't read GPU status: {error}</p> : null}
      {data && data.devices.length === 0 ? (
        <p className={styles.empty}>No NVIDIA GPUs found.</p>
      ) : null}
      <div className={styles.list}>
        {data?.devices.map((device) => {
          const usedPercent = device.vram_mb > 0 ? (device.vram_used_mb / device.vram_mb) * 100 : 0;
          return (
            <div
              key={device.uuid}
              className={device.used_by_app ? styles.cardActive : styles.card}
              data-testid="gpu-monitor-card"
            >
              <div className={styles.header}>
                <span className={styles.title}>
                  GPU {device.index} · {device.name}
                </span>
                <Badge
                  appearance={device.used_by_app ? "brand" : "neutral"}
                  size="sm"
                  text={roleLabel(device.app_role, device.used_by_app)}
                />
              </div>
              <SettingsProgressBar percent={Math.min(100, usedPercent)} />
              <div className={styles.meta}>
                <span>
                  Memory {formatGb(device.vram_used_mb)} / {formatGb(device.vram_mb)}
                </span>
                <span>Load {device.utilization_percent ?? "–"}%</span>
                <span>Temp {device.temperature_c ?? "–"}°C</span>
              </div>
              {device.app_role === "helper" ? (
                <span className={styles.loaded}>Loaded: {data.helper_loaded ?? "nothing yet"}</span>
              ) : device.used_by_app ? (
                <span className={styles.loaded}>
                  Loaded: {data.loaded_model ?? "nothing yet (models load on the first generation)"}
                </span>
              ) : null}
            </div>
          );
        })}
      </div>
    </SettingsSubsection>
  );
}
