---
name: Character design
description: Create a character who works on screen and stays the same across shots - want, flaw, opponent, voice - plus a fixed visual description and reference images for consistent generation. Use before a new character's first shot, for a flat character, or when a character looks different from shot to shot.
enabled: true
project: ''
---
# Character design

Two jobs: a character the story needs, and a look the generator can repeat.

## 1. The person
Write five lines, no more:
1. **Want** - a concrete goal we can see them chase (get the money back, win her trust, get out of town).
2. **Misbelief or wound** - what they get wrong about themselves or the world, and where it came from.
3. **Gap** - the difference between who they show and who they are. Character is what they choose under pressure, not what they say about themselves.
4. **Opponent** - who stands in the way, and what that person wants (it must make sense to them).
5. **Voice** - how they talk: short or long sentences, slang, what they never say out loud, one habit (deflects with jokes, asks questions instead of answering).

Show emotion through action and the body (jaw tightens, looks away, laughs too long), never by naming it. This matters twice in OSM: the video model also renders physical cues far better than words like "sad".

For a cast, give each character a different want and a different way of solving problems, so any scene between two of them has friction.

## 2. The fixed look
Write one visual line and reuse it, word for word, in every prompt the character appears in:
"[name or role], [age range], [build], [skin tone], [hair: colour, length, style], [face detail], wearing [two or three garments with colours], [one signature item]."
Example: "Mara, a woman in her early thirties, lean, olive skin, short black hair with a side fringe, a thin scar through her left eyebrow, wearing a faded green field jacket over a grey hoodie, black cargo trousers, a brass compass on a cord."

Rules:
- Pick details a camera sees at a medium shot. Skip eye colour unless you will use close-ups.
- One signature item or colour per character, different from the others, so viewers and the model can tell them apart.
- Change the outfit only when the story changes it, and update the line.
- Real people: never use a real person's name or likeness for a new character.

## 3. Reference images
Before the character's first video, make references so every shot starts from the same face:
1. generate_image a neutral reference: the visual line, a medium shot, front view, plain light background, soft even light. Then a three-quarter view and a full-body view.
2. Show them to the user and wait for approval. Regenerate rather than accept one that is off-model.
3. Use the approved image as the start frame of the character's shots (set_scene_start_frame for storyboard scenes, image_to_video for one-off clips), or pass the references to run_ingredients when a shot needs several characters or props to stay consistent.
4. Check generated clips for consistency and anatomy (hands, arms) before calling a shot done. Look at several frames, not just the first.

## 4. Deliver
Give the user the five lines and the visual line for each character, then the reference images. Keep the visual lines in your replies so they survive a long chat; if the chat is compacted, they must be in the summary.
