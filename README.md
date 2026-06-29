# local-llm

A sandbox for running small LLMs locally using the standalone [`llama-server`](https://github.com/ggml-org/llama.cpp) binary from `llama.cpp`. The Python pipeline downloads models from HuggingFace, serves them over an OpenAI-compatible HTTP API, and processes PDF documents through the running server.

## Prerequisites

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/) (package manager)
- `llama-server.exe` — see [llama-server setup](#llama-server-setup)
- A HuggingFace account with read access to gated models (if downloading Gemma)

## llama-server setup

This project does **not** use `llama-cpp-python` bindings. Instead it relies on the prebuilt `llama-server` binary, which avoids Windows-specific compiler and instruction-set issues. See [docs/llama-server-setup.md](docs/llama-server-setup.md) for a full explanation of why this approach was chosen.

**One-time setup:**

1. Download a Windows CPU build from the [`llama.cpp` releases page](https://github.com/ggml-org/llama.cpp/releases). The asset is named `llama-bXXXX-bin-win-cpu-x64.zip`.
2. Unzip to a short path outside of any cloud-synced folder (e.g. `C:\llama\`).

**Starting the server** (run from the unzipped folder):

```powershell
llama-server.exe -m "C:\path\to\model.gguf" -c 16000 --port 8080 --jinja
```

| Flag | Purpose |
|------|---------|
| `-m` | Absolute path to the `.gguf` model file |
| `-c 16000` | Context window size (tokens) |
| `--port 8080` | HTTP port the Python client connects to |
| `--jinja` | Use the model's embedded Jinja chat template (required for Gemma 4) |

Leave this terminal open. Once the server prints that it is listening on `http://127.0.0.1:8080`, it is ready.

**Verify the server is running:**

```powershell
# Open in browser for the built-in web UI (see image bellow)
start http://localhost:8080

# Or from a terminal (use curl.exe, not PowerShell's curl alias)
curl.exe http://localhost:8080/v1/models
```

![](docs/builtin-webui.png)

## Python environment setup

```powershell
uv sync
```

## Configuration

Create a `.env` file in the project root (see `env_example.txt` file):

```env
HF_TOKEN=hf_...
PATH_TCS=C:\path\to\your\pdf\folder
```

| Variable | Description |
|----------|-------------|
| `HF_TOKEN` | HuggingFace access token. Required to download gated models (e.g. Gemma). Get one at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). |
| `PATH_TCS` | Directory containing the PDF files to be processed by the `--process-tcs` pipeline. |

## Usage

`main.py` is the entry point and exposes a CLI with three flags that can be combined freely:

```
python main.py [--model {mistral,gemma}] [--download] [--process-tcs]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `gemma` | Which model to use. Selects the HuggingFace repo, GGUF filename, and tokenizer. |
| `--download` | off | Download the selected model's GGUF file from HuggingFace into `models/`. Skips if the file already exists. |
| `--process-tcs` | off | Run the PDF extraction pipeline against all files in `PATH_TCS`. Requires the llama-server to be running. |

**Examples:**

```powershell
# Download the Gemma model
python main.py --model gemma --download

# Process PDFs with the default (gemma) model
python main.py --process-tcs

# Download Mistral and immediately process PDFs
python main.py --model mistral --download --process-tcs
```

## Project structure

```
local-llm/
├── main.py               # CLI entry point
├── src/
│   ├── model_forge.py    # ModelForge class — model lifecycle and inference
│   └── process_tc.py     # PDF processing pipeline
├── models/               # Downloaded GGUF files (git-ignored)
├── data/                 # Input PDFs and output results
├── docs/
│   └── llama-server-setup.md
└── pyproject.toml
```

## How the code works

### `main.py`

Parses CLI arguments, instantiates `ModelForge` with the selected model, then calls `download_model()` and/or `process_tc()` depending on which flags were passed. Logging is configured at the `INFO` level.

### `src/model_forge.py` — `ModelForge`

Central class that owns the model configuration and exposes all LLM operations. It is initialized once in `main.py` and passed around.

| Method | What it does |
|--------|-------------|
| `__init__` | Loads the tokenizer from HuggingFace and sets up a `RecursiveCharacterTextSplitter` (chunk size 8 000 tokens, 250-token overlap). |
| `download_model()` | Downloads the GGUF file via `hf_hub_download` into `models/`. No-ops if the file is already present. |
| `init_model(temperature)` | Creates a `ChatOpenAI` client pointed at `http://localhost:8080/v1` — the running llama-server. No model is loaded in Python; the server holds it in memory. |
| `model_inference(system, message)` | Sends a system + human message pair to the server and returns the raw `AIMessage`. Mistral models receive both messages merged into a single `HumanMessage` (Mistral's template does not support native system roles). |
| `model_inference_json_output(system, message, schema)` | Same as above but uses LangChain's `with_structured_output` to enforce a Pydantic schema via `json_schema` mode. |
| `_load_pdf(file)` | Reads a PDF with `pypdf` and concatenates all pages into one string. |
| `_split_text(text)` | Splits a string into chunks using the tokenizer-aware splitter. |

**Supported models:**

| Key | HuggingFace repo | GGUF file |
|-----|-----------------|-----------|
| `gemma` | `bartowski/gemma-4-12B-it-GGUF` | `gemma-4-12B-it-Q4_K_M.gguf` |
| `mistral` | `bartowski/Mistral-7B-Instruct-v0.3-GGUF` | `Mistral-7B-Instruct-v0.3-Q4_K_M.gguf` |

### `src/process_tc.py`

Implements a crash-resumable PDF batch pipeline.

1. **Resume detection** — reads `data/processed_tcs.jsonl` (newline-delimited JSON) to identify already-completed files, tolerating a truncated last line from a previous crash.
2. **Chunked inference** — for each unprocessed PDF, loads and splits the text, then sends each chunk to the model using `model_inference_json_output` with the `DataAcquisition` Pydantic schema.
3. **Aggregation** — if *any* chunk returns `has_data_acquisition: true`, the document is marked positive. All per-chunk descriptions are joined with ` | `.
4. **Append-only output** — results are written to `data/processed_tcs.jsonl` one line at a time (with `flush()` after each), so progress is preserved even if the process is interrupted mid-batch.

**`DataAcquisition` schema:**

```python
class DataAcquisition(BaseModel):
    has_data_acquisition: bool   # True if the text mentions acquiring/purchasing data
    data_description: Optional[str]  # One-sentence summary if True, else null
```

## Known issues

**SSL certificate error when downloading models from HuggingFace**

Some WiFi networks (e.g., networks with SSL inspection) block `hf_hub_download` with an SSL certificate error. If you hit this, download the GGUF file manually from the HuggingFace website and place it in the `models/` directory — the `--download` flag will then skip it automatically since the file already exists.
