param([int]$Experts=14,[int]$Port=8080)
$ErrorActionPreference='Stop'
$first='Qwen4-35B-A3B-last8-calibrated-00001-of-00002.gguf'; $second='Qwen4-35B-A3B-last8-calibrated-00002-of-00002.gguf'
if(!(Test-Path $first) -or !(Test-Path $second)){throw '请把两个 GGUF 分片放在本脚本同一目录。'}
if($Experts -notin @(13,14)){throw 'Experts 只能是 13 或 14。'}
& llama-server.exe --model $first --ple $second --override-kv "qwen4exp.expert_used_count=int:$Experts" --gpu-layers 0 --no-op-offload --threads 8 --threads-batch 12 --ctx-size 65536 --parallel 1 --load-mode mmap --lazy-mode on --reasoning off --host 127.0.0.1 --port $Port
