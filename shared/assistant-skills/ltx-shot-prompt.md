---
name: LTX shot prompt
description: Write the video prompt for one shot or scene for LTX video models - shot, setting and light, action, characters, one camera move, sound and dialogue, in one present-tense paragraph. Use whenever you write or fix a prompt for generate_scene, generate_video, image_to_video or a storyboard scene.
enabled: true
project: ''
---
# LTX shot prompt

## 1. The shape
One paragraph, present tense, 4-8 sentences, under about 200 words. No lists, no tags, no "4k, masterpiece" keywords: LTX reads prose. Follow this order:
1. **Shot** - size and angle: "A medium close-up, eye level," or "A wide establishing shot from a low angle,".
2. **Setting and light** - place, time, weather, light source and its colour, one or two textures. One light logic per shot (a single warm lamp, or cold daylight through blinds), never mixed sources.
3. **Action** - what happens, in time order, with real verbs: walks, turns, sets down, exhales. Match the amount of action to the length: one or two actions for 4-6 s, three or four for 8-10 s.
4. **Characters** - the fixed visual line from the Character design skill, word for word, and where they are in frame (left third, centre). Emotion as body cues, not labels.
5. **Camera** - one move, relative to the subject, and how the frame looks when it ends.
6. **Sound** - ambience, effects, music or "no music", then dialogue.

## 2. Camera words that work
Use these plainly: static frame, slow push in, pull back, pans across, tilts up, tracks alongside, follows from behind, circles around, handheld, over-the-shoulder, overhead view. Shot sizes: extreme wide, wide, medium wide, medium, medium close-up, close-up, extreme close-up.
- One move per shot. "Pans left then pushes in" is two shots.
- End state: "slowly pushes in until her face fills the frame".
- Faces stay sharper in closer shots. In wide shots keep people at a steady distance or turned away.
- No sudden zooms or whip pans.

## 3. Sound and dialogue
LTX makes the sound with the picture, so describe it.
- Ambience and effects in plain words: "rain drums on the tin roof, a distant siren".
- Music: style and level ("a low cello drone", "no music").
- Dialogue in quotes with the speaker and delivery: The woman says quietly, "You kept it." Language or accent when it matters.
- Keep lines short for the length (about 2 words per second at most), and write pauses in: "a beat of silence".

## 4. Avoid
- On-screen text, captions, signs with words, logos, subtitles. Write "no text" if a sign or screen is in frame; describe screens as glowing or blurred.
- Chaotic physics (crowds fighting, liquids exploding, many moving objects). Keep motion simple and plausible.
- Crowded frames: one to three people in focus.
- Abstract words with no picture ("a sense of loss"); say what we see.
- Contradicting the start frame: when a scene has a start image, describe what moves from that image, not a new composition.

## 5. Start images and multi-shot
- **Image to video:** the image already fixes look and framing. The prompt describes the motion, the camera move and the sound, and repeats the key subject so it stays put. One continuous take.
- **Multi-shot (LTX 2.5):** 2-4 shots in one paragraph, in order, naming each cut ("Hard cut to a close-up of..."). At each cut restate size and angle, reuse the same names for the same people, and say whether the sound carries over. Prefer separate storyboard scenes unless the user wants one clip.

## 6. Example
A medium close-up at eye level in a cramped night-shift diner. Cold fluorescent light flickers overhead and rain streaks the window behind her. Mara, a woman in her early thirties with short black hair and a faded green field jacket, sits in a red vinyl booth, turns a brass compass over in her fingers, then stops and looks up toward the door. Her jaw tightens. The camera slowly pushes in until her eyes fill the frame. Rain drums on the glass, a fridge hums, no music. She says quietly, "You came back."

## Checks
Read the prompt back: one paragraph, a verb in most sentences, one camera move, the character line exactly as before, sound described, no on-screen text, and the action fits the scene's length.
