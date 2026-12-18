---
name: Episode breakdown
description: Break one episode (or a short film) into acts, scenes and shots that fit OSM's 2-20 second scenes, then add them to the storyboard in that episode. Use when the user wants an episode written, outlined or put on the storyboard.
enabled: true
project: ''
---
# Episode breakdown

## 1. Shape the episode
Pick the shape from the runtime. A generated episode is short: count in shots, not pages.
- **Under 2 minutes (10-20 shots):** hook, problem, turn, payoff.
- **2-6 minutes (20-60 shots):** cold open, then three acts. Act 1 sets the problem and ends on a decision. Act 2 makes it worse and ends on the lowest point. Act 3 resolves it and leaves one new question.
- **Longer:** cold open plus four acts, each ending on an act-out: a reveal, a reversal, a threat or a choice.

Weave stories: an A story (the episode's problem, most scenes), a B story (a regular's personal thread, a few scenes) and at most one C runner (a small recurring gag or clue). Cut between them at moments of tension, never in the middle of a calm beat.

## 2. Scenes, then shots
Write the scene list first: for each scene, where, who, and what changes. A scene where nothing changes (no new information, no decision, no shift in power) is cut or merged.

Then split each scene into shots. One OSM scene is one shot. For each shot decide:
- **Size and purpose:** wide (where are we), medium (who is doing what), close-up (what they feel), insert (the object that matters), reaction.
- **Length:** 2-4 s for inserts and reactions, 5-8 s for a line of dialogue or an action, 10-20 s only for a long take with one continuous action.
- **Dialogue:** at most one or two short lines per shot. A speech is split across shots and reactions.

Enter scenes late and leave early: start on the action, not on someone walking in.

## 3. Continuity
- Keep the 180-degree line: in a two-person scene, if A is on the left in one shot, A stays on the left.
- Describe every recurring character the same way in every prompt (same age, hair, clothes), or attach their ingredient.
- Keep the time of day and light consistent inside a scene.
- Reuse locations; describe a location the same way each time it returns.

## 4. Show the plan, then build
Show the user a numbered shot list first: shot number, act, size, length, a one-line action, dialogue. Wait for approval or changes. Then:
1. If the episode does not exist, add_episode. Otherwise use get_project to find its episode_id.
2. add_scene for each shot in order, with episode_id, act (e.g. "Act I", "Cold open"), duration, title (short, e.g. "3. Mara finds the key"), dialog, and a prompt written with the LTX shot prompt skill.
3. Put camera notes for people in shot_notes, not in the title.
4. Ask before generating: generating a full episode is a lot of GPU time. When asked, generate_scene one scene at a time within the job limit, starting with the shots that set the look (the first wide shot and each character's first close-up), so the user can approve the look before the rest.

## Checks
- Every act ends on something that makes us want the next one.
- Every shot has a job; no two neighbouring shots have the same size and angle.
- The episode makes sense with the sound off, and needs no on-screen text.
