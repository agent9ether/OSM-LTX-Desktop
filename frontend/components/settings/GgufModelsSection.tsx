import { Fragment, useCallback, useEffect, useState } from "react";

import { useAppSettings } from "@/contexts/AppSettingsContext";
import { Button } from "@/ds/Button/Button";
import { ApiClient, type ApiSuccessOf } from "@/lib/api-client";
import { formatBytes } from "@/lib/format";

import {
  ModelCatalogActionGroup,
  ModelCatalogCellText,
  ModelCatalogDetailRow,
  ModelCatalogEmpty,
  ModelCatalogNameCell,
  ModelCatalogSizeCell,
  ModelCatalogSizeText,
  ModelCatalogStatusBadge,
  ModelCatalogTable,
  modelCatalogActionButtonClassName,
  modelCatalogRowClassNames,
} from "./ModelCatalogTable";
import { SettingsHint, SettingsProgressBar, SettingsSubsection } from "./SettingsContent";

type GgufModels = ApiSuccessOf<"listGgufModels">;
type GgufModel = GgufModels["models"][number];

// Poll fast while a conversion runs, slowly otherwise (files can be added or removed outside the app).
const POLL_CONVERTING_MS = 1000;
const POLL_IDLE_MS = 10000;

const KIND_LABEL: Record<GgufModel["kind"], string> = {
  transformer: "Video transformer",
  text_encoder: "Text encoder",
};

function pickGgufFile(): Promise<string | null> {
  return window.electronAPI
    .showOpenFileDialog({
      title: "Choose an LTX 2.5 GGUF model",
      filters: [{ name: "GGUF models", extensions: ["gguf"] }],
      properties: ["openFile"],
    })
    .then((paths) => paths?.[0] ?? null);
}

/**
 * OSM: GGUF models for LTX 2.5. Import converts a .gguf (transformer or Gemma text encoder) into the
 * models folder; the list shows each converted file and which one the next generation uses.
 */
export function GgufModelsSection({ active }: { active: boolean }) {
  const { notifyModelsChanged } = useAppSettings();
  const [data, setData] = useState<GgufModels | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);

  const refresh = useCallback(async () => {
    const result = await ApiClient.listGgufModels();
    if (result.ok) {
      setData(result.data);
    } else {
      setError(result.error.message);
    }
    return result.ok ? result.data : null;
  }, []);

  const converting = data?.import_progress?.status === "converting";
  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = async () => {
      await refresh();
      if (!cancelled) timer = setTimeout(poll, converting ? POLL_CONVERTING_MS : POLL_IDLE_MS);
    };
    void poll();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [active, converting, refresh]);

  // A finished import adds a model the rest of the app should see.
  const importStatus = data?.import_progress?.status;
  useEffect(() => {
    if (importStatus === "complete") notifyModelsChanged();
  }, [importStatus, notifyModelsChanged]);

  const run = async (action: () => Promise<{ ok: boolean; error?: { message: string } }>) => {
    setPending(true);
    setError(null);
    try {
      const result = await action();
      if (!result.ok) setError(result.error?.message ?? "Something went wrong.");
      else notifyModelsChanged();
    } finally {
      await refresh();
      setPending(false);
    }
  };

  const startImport = async () => {
    const path = await pickGgufFile();
    if (!path) return;
    await run(async () => {
      await ApiClient.dismissGgufImport();
      return ApiClient.importGgufModel({ gguf_path: path });
    });
  };

  const deleteModel = (model: GgufModel) => {
    const message = model.in_use
      ? `Delete ${model.file_name}? It is the ${KIND_LABEL[model.kind].toLowerCase()} in use, so generations will use another one (or stop working until you import one). The file is deleted from disk and cannot be restored.`
      : `Delete ${model.file_name}? The file is deleted from disk and cannot be restored.`;
    if (!window.confirm(message)) return;
    void run(() => ApiClient.deleteGgufModel(model.file_name));
  };

  if (!active) return null;

  const progress = data?.import_progress;
  const busy = pending || converting;
  const transformers = data?.models.filter((m) => m.kind === "transformer") ?? [];
  const usingOriginal =
    data?.original_transformer_available === true && !transformers.some((m) => m.in_use);

  return (
    <SettingsSubsection
      title="GGUF models"
      description={
        <>
          Import an LTX 2.5 GGUF transformer or Gemma text encoder. It is converted once into{" "}
          <code>{data?.folder ?? "the models folder"}</code>; the original .gguf is not changed.
        </>
      }
      headerTrailing={
        <Button
          appearance="neutral"
          hierarchy="secondary"
          size="md"
          label="Import GGUF…"
          disabled={busy || !data}
          onClick={() => void startImport()}
        />
      }
    >
      {error && <SettingsHint variant="warning">{error}</SettingsHint>}

      {progress && (
        <div className="mb-3 flex flex-col gap-2">
          {progress.status === "converting" && (
            <>
              <div className="flex items-center justify-between gap-3">
                <ModelCatalogCellText>
                  Converting {progress.source_name} →{" "}
                  {progress.file_name} ({formatBytes(progress.written_bytes)} of{" "}
                  {formatBytes(progress.total_bytes)})
                </ModelCatalogCellText>
                <Button
                  appearance="neutral"
                  hierarchy="secondary"
                  size="md"
                  label="Cancel"
                  onClick={() => void run(() => ApiClient.cancelGgufImport())}
                />
              </div>
              <SettingsProgressBar
                percent={progress.total_bytes ? (progress.written_bytes / progress.total_bytes) * 100 : 0}
              />
            </>
          )}
          {progress.status === "complete" && (
            <SettingsHint>
              Imported {progress.file_name}.
              {progress.kind === "transformer" ? " Choose Use on it below to generate with it." : ""}
            </SettingsHint>
          )}
          {progress.status === "cancelled" && (
            <SettingsHint>Import of {progress.source_name} cancelled. Nothing was written.</SettingsHint>
          )}
          {progress.status === "error" && (
            <SettingsHint variant="warning">
              Import of {progress.source_name} failed: {progress.error}
            </SettingsHint>
          )}
        </div>
      )}

      {!data ? <ModelCatalogEmpty message="Loading GGUF models..." /> : null}
      {data && data.models.length === 0 && !data.original_transformer_available ? (
        <ModelCatalogEmpty message="No GGUF models yet. Use Import GGUF… to add one." />
      ) : null}

      {data && (data.models.length > 0 || data.original_transformer_available) && (
        <ModelCatalogTable>
          {data.original_transformer_available && (
            <tr className={modelCatalogRowClassNames()}>
              <ModelCatalogNameCell>
                <div className="flex min-w-0 flex-col">
                  <ModelCatalogCellText>Original transformer (bf16)</ModelCatalogCellText>
                  <ModelCatalogSizeText>Video transformer</ModelCatalogSizeText>
                </div>
              </ModelCatalogNameCell>
              <ModelCatalogSizeCell>
                <ModelCatalogSizeText>—</ModelCatalogSizeText>
              </ModelCatalogSizeCell>
              <ModelCatalogActionGroup
                action={
                  usingOriginal ? (
                    <ModelCatalogStatusBadge label="In use" solo />
                  ) : (
                    <Button
                      appearance="neutral"
                      hierarchy="secondary"
                      size="md"
                      className={modelCatalogActionButtonClassName()}
                      label="Use"
                      aria-label="Use the original bf16 transformer"
                      disabled={busy}
                      onClick={() => void run(() => ApiClient.useGgufTransformer({ file_name: null }))}
                    />
                  )
                }
              />
            </tr>
          )}
          {data.models.map((model) => (
            <Fragment key={model.file_name}>
              <tr className={modelCatalogRowClassNames()}>
                <ModelCatalogNameCell>
                  <div className="flex min-w-0 flex-col">
                    <ModelCatalogCellText>
                      {KIND_LABEL[model.kind]} · {model.quant}
                    </ModelCatalogCellText>
                    <ModelCatalogSizeText>{model.file_name}</ModelCatalogSizeText>
                  </div>
                </ModelCatalogNameCell>
                <ModelCatalogSizeCell>
                  <ModelCatalogSizeText>{formatBytes(model.size_bytes)}</ModelCatalogSizeText>
                </ModelCatalogSizeCell>
                <ModelCatalogActionGroup
                  status={model.in_use ? <ModelCatalogStatusBadge label="In use" /> : undefined}
                  leading={
                    !model.in_use && model.kind === "transformer" ? (
                      <Button
                        appearance="neutral"
                        hierarchy="secondary"
                        size="md"
                        className={modelCatalogActionButtonClassName()}
                        label="Use"
                        aria-label={`Use ${model.file_name}`}
                        disabled={busy}
                        onClick={() =>
                          void run(() => ApiClient.useGgufTransformer({ file_name: model.file_name }))
                        }
                      />
                    ) : undefined
                  }
                  action={
                    <Button
                      appearance="neutral"
                      hierarchy="secondary"
                      size="md"
                      className={modelCatalogActionButtonClassName()}
                      label="Delete"
                      aria-label={`Delete ${model.file_name}`}
                      disabled={busy}
                      onClick={() => deleteModel(model)}
                    />
                  }
                />
              </tr>
              {model.kind === "text_encoder" && !model.in_use && (
                <ModelCatalogDetailRow>
                  <SettingsHint>
                    Only one text encoder is used: the first by name. Delete the one you don't want.
                  </SettingsHint>
                </ModelCatalogDetailRow>
              )}
            </Fragment>
          ))}
        </ModelCatalogTable>
      )}
    </SettingsSubsection>
  );
}
