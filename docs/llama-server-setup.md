# Running Gemma 4 12B Locally via `llama-server`

Documentation of how the local LLM was set up on a Windows laptop, why the prebuilt `llama.cpp` server was chosen over the `llama-cpp-python` bindings, and how to start it.

## Summary

The goal was to run `gemma-4-12B-it-Q4_K_M.gguf` locally for batch text/PDF extraction. The original plan was to use the `llama-cpp-python` bindings directly. That path failed repeatedly due to a stack of Windows- and CPU-specific issues, so the working solution is the **standalone prebuilt `llama.cpp` server** (`llama-server.exe`), called from Python over its OpenAI-compatible HTTP API.

## Why not `llama-cpp-python`?

Four separate problems were hit, in order, trying to get the bindings working:

1. **Illegal instruction crash (`0xc000001d`).** The prebuilt PyPI wheel used CPU instructions this machine doesn't support. The crash fired at the `q4_K_8x8` tensor-repack step, which uses AVX-512 — disabled/fused off on a Intel chip (Family 6, Model 189; Raptor/Meteor Lake era). Setting `GGML_CPU_REPACK=0` and reinstalling from the CPU wheel index both failed to resolve it.

2. **No source distribution.** Building from source with `--no-binary` failed because recent `llama-cpp-python` releases publish only wheels, no sdist on PyPI.

3. **Filename too long.** Installing from the GitHub source (`git+https://...`) failed during submodule checkout — the vendored `llama.cpp` now includes a deeply-nested Svelte UI that exceeds the Windows 260-char `MAX_PATH` limit. Fixed with `git config --global core.longpaths true`.

4. **No C/C++ compiler.** With long paths fixed, the build then failed because MSVC Build Tools (and `nmake`) are not installed, and cannot be added.

At point (4), local compilation was no longer viable. The prebuilt server avoids **all four** problems: no wheel/instruction mismatch (the binary detects the CPU's instruction set at runtime), no sdist needed, no submodule checkout, no compiler. It also ships a current `llama.cpp`, so the newer `gemma4` architecture is supported out of the box.

## Setup (one time)

1. Download a Windows CPU build from the [`llama.cpp` releases page](https://github.com/ggml-org/llama.cpp/releases). The asset is named like `llama-bXXXX-bin-win-cpu-x64.zip`. The version used here was **b9787**.
2. Unzip to a short path outside cloud storage (such as OneDrive, e.g. `C:\llama\`). Keeping it out of cloud storages avoids sync hardlink issues; a short path avoids `MAX_PATH` problems.

The binary is self-contained — no install step, no dependencies.

## Starting the server

From the unzipped folder:

```powershell
cd C:\llama\llama-b9787-bin-win-cpu-x64
llama-server.exe -m "C:\PATH\TO\MODEL\gemma-4-12B-it-Q4_K_M.gguf" -c 16000 --port 8080 --jinja
```

- `-m` — absolute path to the GGUF model.
- `-c 16000` — context window size.
- `--port 8080` — HTTP port.
- `--jinja`` — model's embedded Jinja template

Leave this terminal window open; it is the running server. It prints the tensor-loading log, then a line confirming it is listening on `http://127.0.0.1:8080`.

The `--jinja` flag matters — it tells llama.cpp to use the model's embedded Jinja template from the GGUF rather than a hardcoded built-in one. Gemma 4's template is what knows how to render the native system role.

## Verifying it works

There are two different ways to verify that it works:

* (Recommended) Open `http://localhost:8080` in a browser. The built-in web UI lets you type a prompt and see the model respond — the fastest confirmation that the model loaded and the instruction-set issue is gone.

![](builtin-webui.png)

* From a terminal (note: use `curl.exe`, not PowerShell's `curl` alias):

```powershell
curl.exe http://localhost:8080/v1/models
```

## Calling it from Python

The server exposes an OpenAI-compatible API, so it slots into LangChain via `ChatOpenAI` with a custom `base_url`:

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://localhost:8080/v1",
    api_key="not-needed",  # required by client, ignored by server
    model="gemma-4-12b",   # cosmetic for a single-model server
    temperature=0,
)

response = llm.invoke("Extract the country names from: ...")
print(response.content)
```

The model is held in memory and requests are processed serially by default, so batch work loops documents through the one running server rather than spawning a model per process — keeping memory flat (~7 GiB for this model).

## References

- **`llama-server` README** (canonical) — full REST API, web UI, and complete list of launch flags (context size, parallel slots, KV cache types, etc.): <https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md>
- **Releases page** — where the prebuilt zips live; asset naming follows `llama-<version>-bin-<os>-<feature>-<arch>.zip`. Download, unzip, run from that directory: <https://github.com/ggml-org/llama.cpp/releases>
- **llama.cpp main repo** — project overview and general usage: <https://github.com/ggml-org/llama.cpp>
- **Liquid AI deployment guide** — concise third-party walkthrough of zip selection and the server start command, matching this CPU-only Windows setup: <https://docs.liquid.ai/deployment/on-device/llama-cpp>
