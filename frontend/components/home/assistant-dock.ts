/**
 * OSM: the docked assistant's open state, for pages that hide the shell header (a project's tabs)
 * and show their own button for it. Null outside DesktopHomeLayout.
 */
import { createContext, useContext } from "react";

export interface AssistantDock {
  open: boolean;
  toggle: () => void;
}

export const AssistantDockContext = createContext<AssistantDock | null>(null);

export function useAssistantDock(): AssistantDock | null {
  return useContext(AssistantDockContext);
}
