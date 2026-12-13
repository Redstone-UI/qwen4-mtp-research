# Reproduce the CPU measurements

Run commands from the repository root in 64-bit PowerShell. For the archived numbers alone, `python analysis.py` needs neither weights nor a DLL. The live benchmark uses Windows x64, Python 3.14, NumPy 2.5.5 and the Zen 4 CPU backend. Run one inference process at a time. The published policy is frozen in `policy.json`.

## Prepare the runtime and model

1. Extract `llama-b12986-bin-win-vulkan-x64.zip` from [llama.cpp b12986](https://github.com/ggml-org/llama.cpp/releases/tag/b12986) to a separate directory. The archive SHA-256 is `2ed5c3ed6c322f96a9e928b1967301f48673348005474dffde32c9e6e52f96e7`. Point `$dll` at the directory containing `llama.dll`, `ggml.dll`, CPU backends and `llama-server.exe`. The native runner checks the exact `llama.dll` digest and C structure sizes for [this revision](https://github.com/ggml-org/llama.cpp/commit/78ab1ed222410777bc1431254de47f2fae04428f). Other builds may have an incompatible ABI.
2. Place both [Last8 Calibrated shards](https://huggingface.co/redstone-ui/Qwen4-35B-A3B-Last8-Calibrated-k14-GGUF/tree/4038e3e9e73f4e8cad28616cdb994efe7d62e34f) under `benchmark/weights/` with their original names. Skip the `hf download` line if both are available. On NTFS you can hard-link existing files on the same volume. Allow about 56 GiB free for a fresh build including the inputs, or 25 GiB extra if they already exist. The live pair occupies about 31.05 GiB on disk and uses memory mapping and lazy loading.
3. Restore the prediction head. The script requests the donor header and a contiguous 566.37 MiB range from the pinned URL in [build-manifest.json](build-manifest.json). It checks byte ranges, all 30 padded tensor hashes, both input digests and the complete rebuilt shard. It preserves 881 trunk tensors, hard-links the second shard and removes downloaded chunks after successful assembly. Use a volume supporting hard links.

```powershell
$dll = 'C:\llama-b12986'
$env:OPENBLAS_NUM_THREADS = '1'
python -m pip install numpy==2.5.5 huggingface_hub
hf download redstone-ui/Qwen4-35B-A3B-Last8-Calibrated-k14-GGUF --revision 4038e3e9e73f4e8cad28616cdb994efe7d62e34f --include '*.gguf' --local-dir benchmark/weights
python benchmark/restore_mtp.py
$model = 'benchmark/weights/Qwen4-35B-A3B-last8-mtp-00001-of-00002.gguf'
```

## Run the 40 requests

```powershell
python benchmark/mtp_tasks.py --dll $dll --model $model --experts 8 --modes policy --out benchmark/results/first
python benchmark/mtp_tasks.py --dll $dll --model $model --experts 8 --modes w0 policy --out benchmark/results/repeat
python benchmark/mtp_tasks.py --dll $dll --model $model --experts 14 --modes policy w0 --out benchmark/results/main
python benchmark/mtp_tasks.py --dll $dll --model $model --experts 14 --modes splice --out benchmark/results/copy
python benchmark/mtp_tasks.py --dll $dll --model $model --experts 10 --modes policy --out benchmark/results/exploratory
python benchmark/mtp_tasks.py --dll $dll --model $model --experts 10 --modes policy --out benchmark/results/exploratory-repeat
python benchmark/pack.py benchmark/results/repeat/policy-k8 benchmark/results/repeat.jsonl
```

Choose a fresh output directory for another run. Each mode writes one JSON per request plus `summary.json`. A process warms up once and shares a model and two contexts across modes. Read `emitted_tps` for decode delivery. It divides the sum of output lengths minus one per nonempty answer by total decode seconds. EOS takes time but adds no delivered token. The legacy `tps` field counts EOS checks. `end_to_end_tps` includes reset, prefill and the first token, excluding load, tokenization, text conversion and grading. Pool repeats by summing counts and times before division. `peak_ws` is a process high-water mark in bytes, shared by modes in the same process.

`w0` uses greedy serial decoding. `policy` pays for up to five drafts based on prefix confidence. `splice` also tries to continue a matching suffix from the current request. The target verifies every proposal. Changing `--experts` overrides `qwen4exp.expert_used_count` in the shared model and changes the target itself. All chat runs here use plain greedy logits without a separate calibration adapter or language prefix. No perplexity is inferred from generated answers. `raw_hits` counts direct passes on the frozen grader. `hits` permits removal of one outer Markdown fence. The `TARGET` label in `tasks_v1.py` identifies a historical comparator. These commands call only local inference.

## Run the completion controls

```powershell
python benchmark/mtp_server.py --server "$dll\llama-server.exe" --model $model --widths 0 1 2 3 4 5 6 7 8
python benchmark/mtp_native.py --dll $dll --model $model --widths 0 1 3 5
python benchmark/mtp_replay.py --dll $dll --model $model
python benchmark/mtp_test.py --dll $dll --model $model
python policy.py --calibration benchmark/results/mtp/native --out benchmark/results/refit.json
```

The server sweep uses a temporary loopback port. `mtp_replay.py` forces common prefixes with the draft head idle. `mtp_test.py` uses three separate prompts and the archived policy. The optional refit writes a new file so timing variation cannot change the published controller. Outputs go under `benchmark/results/mtp/`. The earlier copy oracle uses archived token equalities and block prices in `data/tasks.jsonl` and `data/blocks.json`. Recompute it from those files with `python analysis.py`.
