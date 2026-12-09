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
| `generate_video` | Queues text-to-video, or image-to-video when `image_path` (and optional `end_image_path`) is given. Returns the job. |
| `generate_image` | Queues text-to-image |
| `get_generation` | Status, live progress, error code, output file paths |
| `wait_for_generation` | Waits for a job; on timeout returns the current status and leaves the job running |
| `list_generations` | Running, queued, finished and failed jobs |
| `cancel_generation` | Cancels a job |

Jobs show up in the app's own queue like any other.

`wait_for_generation` returns after at most 50 seconds, under Codex's default 60-second
tool timeout; the agent calls it again until `finished` is true. With a longer client
timeout, set `OSM_MCP_MAX_WAIT_SECONDS` in the server's env.
