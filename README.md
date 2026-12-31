# Aerva v1.0 (Rust)

**Aerva** is a local-first, autonomous AI agent rewritten completely in **Rust** and tuned for **Apple Silicon (Mac mini M4)**.

## Why Rust?

- **Faster execution & lower latency**: Native AArch64 machine code with zero interpreter startup overhead and no GIL.
- **Minimal memory footprint**: No Python runtime, PyTorch, or heavy ML wrappers resident in RAM—bounded conversation history keeps idle memory tiny for always-on background use.
- **True concurrency**: Built on `tokio` for non-blocking I/O, parallel webpage fetching during web research, and async macOS process invocation.
- **Safety by design**: Typed errors, strict URL scheme validation, workspace-sandboxed file access, no shell interpolation on system commands, and opt-in `run_shell`.

## Project Structure

```text
Aerva/
├── Cargo.toml                  # Dependencies & M4-tuned release profile
├── aerva.toml.example          # Optional TOML configuration template
├── models/
│   ├── aerva.onnx              # Custom "Hey Aerva" wake-word model
│   └── aerva.onnx.data
├── WAKE_WORD.md                # Wake-word architecture & training notes
└── src/
    ├── main.rs                 # CLI entrypoint (chat, ask, voice, status, ocr, search)
    ├── config.rs               # Layered config (defaults -> aerva.toml -> AERVA_* env)
    ├── error.rs                # Typed error enum (thiserror)
    ├── llm.rs                  # Async Ollama HTTP client (/api/chat & /api/tags)
    ├── memory.rs               # Atomic persistent JSON memory (~/.aerva/memory.json)
    ├── agent.rs                # Fast-path router + autonomous ReAct agent loop
    ├── tools/
    │   ├── mod.rs              # Tool trait, ToolRegistry, remember/recall tools
    │   ├── system.rs           # macOS apps, URLs, time, hardware, CPU/RAM/disk/net
    │   ├── web.rs              # Async DuckDuckGo search + concurrent scraper
    │   ├── vision.rs           # Silent screencapture + Apple Vision OCR (Swift) / Tesseract
    │   └── filesystem.rs       # Sandboxed read/write/list_dir + opt-in run_shell
    └── voice/
        ├── mod.rs              # Voice utilities & command normalization
        ├── wake_word.rs        # Patience & debounce gate for aerva.onnx scores
        ├── vad.rs              # Zero-allocation streaming RMS energy VAD
        ├── speaker.rs          # Async macOS `say` TTS
        └── listener.rs         # Voice loop + whisper.cpp CLI integration
```

## Quick Start on Mac mini M4

1. **Install Rust & Ollama** (if not already installed):
   ```bash
   brew install rust ollama
   ollama pull qwen3:1.7b
   ```

2. **Build the optimized release binary**:
   ```bash
   cargo build --release
   ```

3. **Run Aerva**:
   ```bash
   # Interactive autonomous chat REPL
   ./target/release/aerva

   # Single-shot autonomous task
   ./target/release/aerva ask "Check my CPU and memory usage and summarize it"

   # System diagnostics & Ollama health check
   ./target/release/aerva status

   # Concurrent web research with citations
   ./target/release/aerva search "latest Apple M4 benchmarks"

   # Capture screen & run local Apple Vision OCR
   ./target/release/aerva ocr

   # Voice mode (with macOS `say` replies; optional whisper.cpp WAV input)
   ./target/release/aerva voice
   ./target/release/aerva voice --audio input.wav
   ```

## Autonomous Features

- **ReAct reasoning loop (`Reason -> Act -> Observe`)**: Calls tools iteratively up to `max_steps` (default `5`) until the user's goal is solved.
- **Dual-format tool parser**: Understands both structured JSON (`{"tool": "...", "args": {...}}`) and legacy single-line commands (`OPEN_APP:Safari`, `SEARCH_WEB:...`), making small local models like `qwen3:1.7b` reliable.
- **Persistent long-term memory**: Facts saved via the `remember` tool persist atomically in `~/.aerva/memory.json` and are recalled automatically on future sessions.
- **Safety guardrails**:
  - `open_url` allows only `http` / `https` schemes by default.
  - `read_file`, `write_file`, and `list_dir` block `..` traversal outside the workspace.
  - `run_shell` is **disabled by default**—enable explicitly with `AERVA_ALLOW_SHELL=true` or `allow_shell_tool = true` in `aerva.toml`.

## Configuration Overrides

Environment variables override `aerva.toml`:

| Variable | Description | Default |
|---|---|---|
| `AERVA_OLLAMA_HOST` | Local Ollama base URL | `http://127.0.0.1:11434` |
| `AERVA_MODEL` | Ollama model tag | `qwen3:1.7b` |
| `AERVA_MAX_STEPS` | Max ReAct iterations per goal | `5` |
| `AERVA_ALLOW_SHELL` | Enable `run_shell` tool (`true`/`false`) | `false` |
| `AERVA_TTS_VOICE` | macOS `say` voice name | system default |
| `AERVA_WAKE_THRESHOLD` | Wake-word confidence threshold | `0.75` |

## Testing

```bash
cargo test
```
