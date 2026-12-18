---
name: Series bible
description: Turn an idea into a TV or web series - logline, the engine that makes episodes, the cast web, season arc and episode list - then set it up as storyboard episodes. Use for a new show, "make this a series", or a show that feels like one movie stretched out.
enabled: true
project: ''
---
# Series bible

A series is a machine that keeps making stories. A film ends its problem; a series keeps its problem alive. Build the machine first, then the episodes.

## 1. Ask only what you cannot decide
If the user gave a premise, do not interview them. Ask at most two questions, and only when the answer changes everything: the tone (comedy, drama, thriller, horror) and the length (episode runtime, episodes per season). Otherwise pick sensible defaults and say what you picked.

## 2. Write these, short
1. **Title and logline.** One sentence: who, what they want, what stands in the way, why it is hard now. Test: could a stranger picture episode 5 from it?
2. **The engine.** One sentence in this shape: "Every episode, [who] must [recurring task or pressure] because [standing situation], but [recurring complication]." Examples of standing situations: a job with new cases, a secret that must be kept, a debt that keeps growing, a place people keep arriving at. If you cannot write this sentence, the idea is a film; say so and offer a limited series or a film instead.
3. **The 100-episode test.** List eight quick episode ideas that come straight out of the engine. If they are hard to find, fix the engine, not the list.
4. **The cast web.** Four to seven regulars. For each: name, one line on what they want, one line on what they hide or get wrong, and who they clash with. Every regular must be in conflict with at least two others; a character who agrees with everyone is cut or changed. Name one opponent with real power over the lead.
5. **The world.** Two or three locations the show returns to. Recurring places keep a generated show consistent and cheap: reuse them.
6. **Season arc.** Where the lead starts, the midseason turn, the finale. One sentence each. The arc changes the lead; the engine stays.
7. **Episode list.** For each episode: title, a one-line A story (the episode's problem) and a one-line B story (a regular's personal thread). End most episodes on a question.
8. **Look and sound.** Two or three lines: palette, light, camera style, era, music. This becomes the house style of every prompt.

## 3. Pilot choice
- **Premise pilot:** shows how the situation starts. Good when the setup is the hook.
- **Typical-episode pilot:** the situation already exists, we drop in. Good when the engine is the hook; easier to generate, since every episode looks like it.

## 4. Put it in OSM
After the user approves the bible (show it first; do not build from an unapproved bible):
- Call add_episode for each episode of the season, titled "Ep 1 - Title" and so on. Use the open project; never create scenes in another project.
- Do not fill every episode with scenes at once. Fill the episode the user wants to make first; use the Episode breakdown skill for that.
- Keep the bible in your reply, not on screen: OSM has no notes field for it. Suggest the user saves it as a text file.
- Recurring characters need a consistent look: use the Character design skill before generating their first shot.

## Checks before you show it
- The engine sentence makes new episodes without new premises.
- Every regular wants something and is opposed by someone.
- The pilot can be told in a few minutes of 5 to 20 second shots.
- Nothing needs on-screen text to be understood.
