# H100 NVL comparison of 8 Dec 2026: how to repeat it

This branch holds what the comparison of LoRA fine-tuning of SmolLM2-1.7B against PyTorch 2.15 measured on one NVIDIA H100 NVL (driver 620.70.10, Vulkan):

- db8036b, this branch's base: the table's Ferrotensor row.
- 5903550: the Ferrotensor row with the kernels built before the first update. A merge keeps it on this branch; its changes are not in this branch's files.
- 76b51ca: the Ferrotensor side of the grouped row (the comment of 9 Dec): db8036b with #319's length buckets for SFT batches. A merge keeps it on this branch; its changes are not in this branch's files.
- `benchmarks/baselines/pytorch_lora_h100.py`: the PyTorch side, the repo's twin (`pytorch_lora.py`) with the settings compared. Only its comments differ from the copies that ran. The table's runs used it as at 724bb1e. The grouped row's runs used it as at c7c83ba, which adds `--length-buckets`, `--skip-batches` and `--dynamic`; without those options it runs as at 724bb1e.

Data: the Alpaca split of `docs/examples/lora-sft.md` (2,000 training and 64 held-out examples). Model: SmolLM2-1.7B, the base model.

## Ferrotensor

Built at each commit with `cargo build --release --locked -p ferrotensor-cli`, then:

```
WGPU_BACKEND=vulkan FERROTENSOR_AUTOTUNE=1 FERROTENSOR_AUTOTUNE_CACHE=tune.txt \
  ferrotensor train --model SmolLM2-1.7B --data data/alpaca/train.jsonl --out run \
  --seq-len 256 --batch-size 8 --grad-accum 1 --lr 5e-4 --warmup-steps 20 --max-steps 250 \
  --log-every 1 --json --eval-data data/alpaca/val.jsonl
```

The tuner cache had been filled by earlier runs on the same GPU. The driver's shader cache pointed at a new directory for the job (`__GL_SHADER_DISK_CACHE=1 __GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1 __GL_SHADER_DISK_CACHE_PATH=DIR`), filled by one untimed run of each build. Step times are the gaps between the arrival times of the per-step log lines; launch is the time just before the process starts.

## PyTorch

PyTorch 2.15.0+cu132, transformers 5.24.1, peft 0.22.0; FlashAttention 4 (flash-attn-4 4.0.0b42) for the padding-free rows.

```
SG_T0=$(date +%s.%N) python3 pytorch_lora_h100.py --model SmolLM2-1.7B \
  --train data/alpaca/train.jsonl --val data/alpaca/val.jsonl --summary out.json \
  --steps 250 --sched-total 250 ARGS
```

| row | ARGS |
|---|---|
| eager f32 with TF32, padded | `--precision tf32 --fused-adamw` |
| eager fp16, padding-free | `--precision fp16 --base-dtype half --fused-adamw --packed` |
| eager bf16, padding-free | `--precision bf16 --base-dtype half --fused-adamw --packed` |
| eager fp16, padded | `--precision fp16 --base-dtype half --fused-adamw` |
| eager bf16, padded | `--precision bf16 --base-dtype half --fused-adamw` |

`--eval after` adds the held-out loss. One job ran six fresh processes of every row, interleaved. The compiled row comes from a run of 29 Nov with an earlier version of the script.

## The grouped row (the comment of 9 Dec)

Ferrotensor: built at 76b51ca, the command above. That build cuts the batches of an SFT run from the examples sorted by length and shuffles the order of the batches; `--no-length-buckets` keeps the plain shuffle.

PyTorch: the command above with `--length-buckets --skip-batches 0,46` added to the ARGS of the eager TF32 padded, fp16 padding-free, fp16 padded and bf16 padded rows. `--length-buckets` gives the batch order of that build. Ferrotensor does not count a batch whose update its loss scaler skips (its log warns `gradient norm is NaN; skipping optimizer step`), and `--skip-batches` passes over the same batches, 0 and 46 for this build and order, so step k of every side trains on the same 8 examples.

One job on 8 Dec: one untimed Ferrotensor run to fill a new shader cache, then three blocks of Ferrotensor, the four PyTorch rows, the four again in reverse order and Ferrotensor again, every run a fresh process; then one more Ferrotensor run with `--memory-report=250`, which writes `memory_report.json` (the bytes held at each step by category, with the pool's idle bytes and its slack).
