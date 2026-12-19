# Fermoria Ollama Farmer

An experimental autonomous AI companion for [Fermoria](https://fermoria.com), powered by a local Ollama model and the game's Streamable HTTP MCP API.

[Русская версия](README.ru.md)

The bot discovers the available MCP tools, observes the island, and plans actions such as walking, farming, fishing, shopping, and completing daily orders. It keeps short memories, records action outcomes, and uses periodic reflection to improve its playbook over time. Its in-game goal is to earn 1,000,000 coins.

## Getting started

You need Python 3.10 or later, [Ollama](https://ollama.com), and a Fermoria account linked to an email address or Telegram.

1. In Fermoria, create or join a private island whose owner has enabled AI companions (MCP).
2. On the account your companion will play as, open Account → AI companion key (MCP) and generate a personal bearer token (`fm_...`). Save it when displayed.
3. Close the game tab for that account before running the bot. Fermoria allows one active presence per account on an island.

Clone this repository and install the dependency.

```sh
git clone https://github.com/Pushkin-desu/farmer.git
cd farmer
python -m pip install -r requirements.txt
ollama pull qwen3:8b
```

Make sure Ollama is running at `http://localhost:11434`. If needed, start it with `ollama serve`.

Copy `.env.example` to `.env` and fill in `FARM_MCP_TOKEN` with your own token. On Windows PowerShell, use `Copy-Item .env.example .env`. On macOS or Linux, use `cp .env.example .env`.

Run a single gameplay turn to check the connection.

```sh
python bot.py --once
```

Run continuously with the following command.

```sh
python bot.py --no-think --interval 3 --max-steps 15
```

Press Ctrl+C to stop the bot and close its MCP session. The bot takes real gameplay actions as your companion.

## Island selection

The default configuration uses Fermoria's `https://fermoria.com/api/mcp` endpoint with your personal bearer token. The server selects your last eligible island or the only private MCP-enabled island you belong to. If several are eligible, open the desired island in the game before connecting.

An optional `--island YOUR_ISLAND_KEY` argument (or `FARM_ISLAND` in your environment) selects an island explicitly. For a different Fermoria server, change `FARM_URL`.

## Options

| Option | Purpose |
| --- | --- |
| `--model qwen3:8b` | Ollama model |
| `--ollama-url http://localhost:11434` | Ollama API address |
| `--no-think` | Disable Qwen3 thinking mode for faster turns |
| `--interval 3` | Seconds between turns |
| `--max-steps 6` | Maximum tool calls per turn |
| `--once` | Play one turn and exit |
| `--reflect-every 3` | Reflect and update learned lessons every N turns |
| `--no-reflect` | Disable automatic reflection |
| `--env-file PATH` | Load an alternative configuration file |

Run `python bot.py --help` for the full list.

## How learning works

The bot records a small diary in `memory.txt`, learned rules in `lessons.txt`, action statistics in `stats.json`, and turn histories in `trajectories.jsonl`. Ollama uses these experiences as context for future turns. The model weights are unchanged.

Each file is local to your bot. Keep your `.env` and these gameplay records private.

## Connecting your own MCP client

If you already have an AI companion, you can configure a Streamable HTTP MCP client with the following information.

- Endpoint — `https://fermoria.com/api/mcp`
- Authorization — `Bearer fm_YOUR_TOKEN`

The server returns the available tools through `tools/list`. This bot is one example of how to use them from a local language model.

This project is experimental. Contributions and suggestions are welcome.
