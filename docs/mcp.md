# Controlling OSM Desktop from Claude Code, Codex and other MCP clients

OSM Desktop ships a local MCP server, `osm_mcp`, that an AI agent can use to queue videos
and images and collect the output files. It runs over stdio: the client starts it, and it
talks to the app's backend on this computer. Nothing is exposed on the network.

## How it finds the app

While the backend runs, it writes `mcp-connection.json` (its URL and this launch's auth
token) to the app data folder and deletes it on exit. The MCP server reads that file on
every call, so restarting the app needs no client changes. Any program running as your
user can read the file and control the app while it is open.

The data folder is found the way the app finds it: `OSM_DESKTOP_DATA_DIR` if set, else
`%LOCALAPPDATA%\OSMDesktop` on Windows, `~/Library/Application Support/OSMDesktop` on
macOS, `$XDG_DATA_HOME/OSMDesktop` on Linux. If you launch the app with
`OSM_DESKTOP_DATA_DIR`, give the MCP server the same value.

## Setup

Replace `<repo>` with the checkout path, for example `H:\OSM-LTX-Desktop`.

Claude Code:

```powershell
claude mcp add osm --scope user -e PYTHONPATH=<repo>\backend -e OSM_DESKTOP_DATA_DIR=H:\OSM-Desktop-Data -- <repo>\backend\.venv\Scripts\python.exe -m osm_mcp
```

Codex (`~/.codex/config.toml`):

```toml
[mcp_servers.osm]
command = '<repo>\backend\.venv\Scripts\python.exe'
args = ["-m", "osm_mcp"]
env = { PYTHONPATH = '<repo>\backend', OSM_DESKTOP_DATA_DIR = 'H:\OSM-Desktop-Data' }
```

## Tools

| Tool | What it does |
|---|---|
| `get_status` | Whether the app is running, GPU, installed and active video models, queue counts |
| `generate_video` | Queues text-to-video, or image-to-video when `image_path` (and optional `end_image_path`) is given. With `audio_path` it queues audio-to-video: the clip runs as long as the audio, keeps it as its sound and moves the lips to it, so a voice made elsewhere stays the same across clips. Returns the job. |
| `generate_image` | Queues text-to-image |
| `get_generation` | Status, live progress, error code, output file paths |
| `wait_for_generation` | Waits for a job; on timeout returns the current status and leaves the job running |
| `list_generations` | Running, queued, finished and failed jobs |
| `cancel_generation` | Cancels a job |

Jobs show up in the app's own queue like any other.

`wait_for_generation` returns after at most 50 seconds, under Codex's default 60-second
tool timeout; the agent calls it again until `finished` is true. With a longer client
timeout, set `OSM_MCP_MAX_WAIT_SECONDS` in the server's env.

## Video editor tools

| Tool | What it does |
|---|---|
| `list_projects` | Editor projects, and whether each is open in the editor |
| `get_project` | Timelines (tracks by index; each clip's id, track, start, duration, end, source_in) and media assets |
| `create_project` | A new empty project with one timeline |
| `add_media` | Copies files, or a finished generation's outputs, into a project as assets |
| `place_clip` | Puts an asset on a track at a time, or after the track's last clip |
| `move_clip` | Moves a clip in time and/or to another track |
| `trim_clip` | Sets which part of the source a clip shows (`source_in`, `duration`) |
| `split_clip` | Cuts a clip in two at a timeline time |
| `delete_clips` | Removes clips from the timeline |
| `undo` | Undoes the last edit in a project open in the editor |

Times are in seconds. A video's linked audio clip moves, trims, splits and is deleted with it.

Editor projects live in the app window, not in the backend, so these tools need the OSM
Desktop window open; otherwise they fail with `EDITOR_NOT_CONNECTED`. The backend hands each
call to the window (`/api/editor-bridge/poll`), which runs it with the editor's own functions:

- a project open in the editor changes on screen, and each tool call is one Undo step there;
- any other project is changed and saved directly (undo is not available for it).

Deleting projects is deliberately not a tool.

## Storyboard tools

A project's Storyboard tab holds its scenes in order. `get_project` lists them under `scenes`
(id, number, title, act, status, length, prompt, dialog, shot notes, versions, current video).

| Tool | What it does |
|---|---|
| `add_scene` | Adds a scene (title, prompt, dialog, shot notes, act, length, status), at the end or after another |
| `update_scene` | Changes a scene's text, length or status (`draft`, `needs-edit`, `approved`, `regenerate`); `asset_id` attaches an existing project video as its version without regenerating or changing timeline clips; with `append_asset_version` it is added as the newest version of a scene that already has one |
| `move_scene` | Moves a scene to another position (1 = first) |
| `generate_scene` | Queues a new version from the scene's prompt and dialog; returns its `generation_id`. `start_frame_path` starts it from a given image instead of the scene's ingredients |
| `set_scene_version` | Picks which generated version is current (1 = first) |
| `storyboard_to_timeline` | Lays every scene's current version out, in order, as a new "Storyboard cut" timeline |

Scene lengths are 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18 or 20 seconds. Generations use the
storyboard's resolution and aspect ratio (set on the Storyboard tab). A finished generation
becomes the scene's newest version and its current one by itself, while the app is open; follow
it with `wait_for_generation`, then `get_project`. Shot notes are for people and are not sent to
the model. `storyboard_to_timeline` never changes existing timelines. Deleting scenes is
deliberately not a tool.

## Ingredients tools

A project's Ingredients tab holds reusable characters, props, wardrobe, locations, vehicles and
styles. `get_project` lists them under `ingredients` (with the scene numbers that use each one).

| Tool | What it does |
|---|---|
| `add_ingredient` | Creates one (type, name, prompt snippet, description, tags, notes, strength, reference images) |
| `update_ingredient` | Changes its fields; omitted ones stay |
| `add_ingredient_images` | Copies more reference images into the project (the first is the main image) |
| `link_ingredient` / `unlink_ingredient` | Uses an ingredient in a scene, or stops using it |
| `set_scene_start_frame` | Starts a scene from an ingredient's main image (image-to-video), or clears it |

How a scene generates:

- **Start frame set**: image-to-video from that ingredient's main image.
- **Linked ingredients with images** (and no start frame): the Ingredients IC-LoRA, with each
  one's main image as a reference (characters first, at most 10) and the highest `strength`
  among them. The prompt follows the recipe's form: `Reference sheet: Left (Character): <snippet>.
  Right (Setting): <snippet>. Generated video: <scene prompt> Jonas says: "…"`. Panels are named
  by position and role only, never by ingredient name, and dialog is spoken inside the scene: in
  testing, names and a separate "Dialogue:" section were drawn as on-screen text, and extra
  negative-prompt words made the LoRA show the reference sheet instead of a scene. The
  Ingredients LoRA must be downloaded (Settings > Models).
- **Otherwise**: text-to-video, with each linked ingredient's prompt snippet added after the
  scene prompt ("Details: Eva (character): …").

LoRAs run on GGUF transformers too: each LoRA's low-rank factors are attached to the packed
layers and applied unfused (`inference/gguf/lora.py`). Image paths are all checked before any
is copied. Deleting ingredients is deliberately not a tool.

## Review tools

The Review tab plays the whole cut, shows Video / Dialog / Transitions / Status lanes, and keeps
per-scene review data. `get_project` reports it for every scene: `comments`, `version_reviews`
(a verdict and note per version), `transition`, `start` / `end` in the cut (from each current
version's real length) and `recent_history`.

| Tool | What it does |
|---|---|
| `add_scene_comment` | Leaves a note on a scene, optionally `at` a moment of its current version; author defaults to "Agent" |
| `resolve_scene_comment` | Resolves (or, with `resolved: false`, reopens) a comment |
| `set_version_verdict` | Marks one version `draft`, `in-review`, `approved` or `rejected`, with an optional note |
| `set_scene_transition` | How a scene starts after the previous one: `cut`, `dissolve`, `fade-black`, `fade-white` |

A verdict belongs to its version's video, so it stays put when versions are added or the current
one changes. `storyboard_to_timeline` turns transitions into timeline clip transitions (0.5 s):
a dissolve joins two clips, a fade covers both edges, a fade on scene 1 fades in, and the
storyboard's "Fade out at the end" fades the last clip out. The editor preview, MP4 export and XML
exports all show these transitions. Every change is also written to the scene's history (newest
200 kept).

## Character Swap tools

Character Swap replaces the main person in a video with a character from one photo. The scene,
camera, motion and sound stay. It runs on the user's local [OpenJutsu](https://github.com/D3voz/openjutsu)
app (ComfyUI and MiniMax H3). Set its address in Settings > GPU > Character Swap (default
`http://127.0.0.1:5190`). Before each swap OSM frees its own GPU memory, because OpenJutsu's
ComfyUI uses the same cards. OSM's own generations wait in the queue until the swap ends. A 6 s
clip takes about 6–13 minutes at 480p, and longer at higher sizes.

| Tool | What it does |
|---|---|
| `swap_character` | Swaps the main person in `video_path` for the character in `character_path`. Optional: `role` (who they are), `resolution` (`480p`–`1080p`, default `736p`), a part (`start_seconds`, `length_seconds` of 2 or more; 0 is the whole video), `keep_lip_sync`, `seed`. Returns the job; follow it with `wait_for_generation` |
| `swap_scene_character` | Swaps the main person in a scene's current version for one of the scene's character ingredients (its main image). The result becomes the scene's next version on its own. Needs the app window open |

`swap_character` checks that OpenJutsu answers first and queues nothing if it does not.
