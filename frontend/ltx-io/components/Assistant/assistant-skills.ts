/** OSM: the assistant Skills panel's form logic, kept apart from React so it can be tested. */

import type { components } from "@/generated/backend-openapi";

export type AssistantSkill = components["schemas"]["AssistantSkill"];
export type AssistantSkillRequest = components["schemas"]["AssistantSkillRequest"];

/** Where a skill is offered: every project, or only the project the user has open. */
export type SkillScope = "all" | "project";

export interface SkillForm {
  name: string;
  description: string;
  body: string;
  enabled: boolean;
  scope: SkillScope;
}

export const SKILL_TEMPLATE = `# What this skill is for

Steps or rules the assistant should follow, one per line:
- ...
`;

export function emptySkillForm(): SkillForm {
  return { name: "", description: "", body: SKILL_TEMPLATE, enabled: true, scope: "all" };
}

export function skillForm(skill: AssistantSkill): SkillForm {
  return {
    name: skill.name,
    description: skill.description,
    body: skill.body,
    enabled: skill.enabled ?? true,
    scope: skill.project ? "project" : "all",
  };
}

/**
 * The request that saves a form. "This project" ties the skill to the open project; with none open, a
 * skill already tied to a project keeps that project, and a new one is for every project.
 */
export function skillRequest(form: SkillForm, workspaceProjectId: string | null, savedProject = ""): AssistantSkillRequest {
  const project = form.scope === "project" ? (workspaceProjectId ?? savedProject) : "";
  return {
    name: form.name.trim(),
    description: form.description.trim(),
    body: form.body,
    enabled: form.enabled,
    project,
  };
}

/** A short line under a skill's name: where it applies, and whether it is off or broken. */
export function skillStatus(skill: AssistantSkill, workspaceProjectId: string | null): string {
  if (skill.error) return `Not used: ${skill.error}`;
  const where = !skill.project
    ? "All projects"
    : skill.project === workspaceProjectId
      ? "This project only"
      : "Another project only";
  return skill.enabled === false ? `Off · ${where}` : where;
}
