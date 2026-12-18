---
name: Start frame prompt
description: Write still-image prompts for start frames, key art and character references (FLUX, Qwen Image and other image models) so they match the video shot that follows. Use before generate_image for a storyboard scene, a poster frame or a look test.
enabled: true
project: ''
---
# Start frame prompt

A start frame fixes the look of a shot: framing, light, faces and wardrobe. The video model then only has to add motion. A good start frame is the first moment of the shot, not its best moment.

## 1. Order
Write one or two sentences of plain description, then the technical look:
1. **Subject and pose** - the character's fixed visual line (from the Character design skill), word for word, and a pose that can start the action (hand resting on the door, about to turn).
2. **Setting** - the place and the details that matter for the shot.
3. **Composition** - shot size, angle, where the subject sits in frame, what is in the foreground and background. Leave room in the frame for the move that follows (space ahead for a pan, a tighter frame for a push in).
4. **Light** - the source, its direction and colour, and the time of day. The same light the video prompt describes.
5. **Look** - "cinematic film still", the lens feel (35mm wide, 85mm portrait, shallow depth of field), the grade (muted teal and amber, warm tungsten), film grain if the series uses it.

Example: Mara, a woman in her early thirties with short black hair and a faded green field jacket, sits in a red vinyl diner booth, a brass compass in her hand, looking toward the door. A night-shift diner with rain on the window. Medium close-up from eye level, Mara on the left third, the door blurred on the right. Cold flickering fluorescent light from above. Cinematic film still, 50mm, shallow depth of field, muted teal grade, fine grain, no text.

## 2. Rules
- Always end with "no text"; never ask for signs, captions, logos or labels with words.
- Match the video: same size, angle, light and wardrobe as the scene's video prompt. If they disagree, the video fights the image.
- One moment, no motion blur, eyes open, hands visible and simple (resting, holding one object). Complex hands in a start frame become worse in motion.
- Use the same aspect ratio as the storyboard's video settings.
- For a series, keep a short house-style phrase (lens, grade, grain) and end every start frame with it.

## 3. Workflow
1. Check list_image_models and use the model the user prefers; otherwise a fast model for look tests and the best one for finals.
2. generate_image, then view it. Check face, hands, wardrobe and that there is no text. Regenerate rather than accept an off-model frame.
3. When the user approves it, set_scene_start_frame on the scene, then write the scene's video prompt as motion from that image (see the LTX shot prompt skill).
4. For a recurring character, reuse their approved reference image as the start of new frames where the image model supports references, so the face holds.
