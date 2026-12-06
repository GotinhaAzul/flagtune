# The model library

Every model `flagtune` knows about lives in one folder under the models root:
a `model.json` manifest with the GGUF paths, and a `profile.json` once it has
been tuned. A relative path lives inside that folder (a catalog download or a
copied import); an absolute path is a *linked* model that stays where you keep
it, so flagtune never moves or deletes it.

The default root is `~/.local/share/flagtune/models` on Linux, `~/Library/Application Support/flagtune/models` on macOS, `%LOCALAPPDATA%\flagtune\models` on Windows; change it with `--dir` or
`FLAGTUNE_MODELS`.

## Bring your own

Any GGUF can join the library, tuned or not. From the UI (**Models → Add a
GGUF**) or the CLI:

```
flagtune import ~/Downloads/My-Model-Q4_K_M.gguf          # link: the file stays where it is
flagtune import ./weights/ --copy --name "My model"       # copy into the library
flagtune import unsloth/Qwen3-8B-GGUF --quant Q4_K_M      # any Hugging Face GGUF repo
flagtune import hf:org/repo --file path/in/repo.gguf --vision --tune --preset quality
flagtune list                                              # what is in the library (--json too)
flagtune tune my-model-q4_k_m                              # measure flags for a library model
```

* **Link** (the default for local files) writes only `model.json`; split shards
  and an `mmproj` sibling are found automatically, an incomplete split is
  refused. Removing a linked model only forgets it.
* **Copy** and **Hugging Face** downloads are owned by flagtune (resumable,
  size-checked).
* A folder of weights is ambiguous by nature: `import` resolves a split model to
  its first shard, ignores mmproj/MTP siblings, and refuses two real models in
  the same folder instead of picking the biggest one.

## Take it out

Nothing is locked in. Every model's sheet (**Use outside flagtune**) and the CLI give
you:

```
flagtune export my-model --print command      # the llama-server line with the measured flags
flagtune export my-model --print script       # run.sh | modelfile (Ollama) | llama-swap
flagtune export my-model ~/elsewhere          # folder: weights + run.sh + Modelfile + profile + README
flagtune export my-model ~/elsewhere --move   # same, and it leaves the library
flagtune remove my-model                      # delete (owned) or forget (linked)
```

The browser can download `run.sh`, `Modelfile`, `profile.json`,
`llama-swap.yaml`, or everything as one streamed `.tar`
(`GET /api/models/<id>.tar`). The exported `run.sh` is relative to its own
folder, so the bundle runs anywhere with a llama.cpp build. Linked models are
always copied, never moved.
