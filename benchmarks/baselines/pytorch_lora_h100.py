#!/usr/bin/env python3
"""PyTorch side of the H100 comparison of 8 Dec 2026: the repo's PyTorch twin
(benchmarks/baselines/pytorch_lora.py at main 36b9824) with the settings the comparison uses.

Same as the twin: ChatML formatting (or none, --no-chat-template) and response-only loss (build_example), sequences
cut at 256 tokens, LoRA rank 8 / alpha 16 on q/k/v/o (PEFT defaults: A ~ U(+-1/sqrt(in)),
B = 0), AdamW (0.9, 0.999, 1e-8, no weight decay), lr 5e-4 with 20 linear warmup steps
then cosine to lr/10, global clipping at 1.0, each sequence's loss its mean over its own
response tokens, a step the mean over its sequences, held-out loss the mean over all
held-out response tokens.

Added for the comparison:
- the train and held-out files the Ferrotensor run reads (the recipe's split);
- Ferrotensor's batch order (DataLoader with seed 0: an LCG Fisher-Yates per epoch), so
  step k trains on the same 8 examples in both frameworks;
- --precision f32 (TF32 off), tf32, bf16 (autocast), fp16 (autocast and a dynamic
  GradScaler starting at 65536, as Ferrotensor's loss scaler);
- --base-dtype half: the frozen base in the autocast dtype, the adapters in f32;
- --compile none|default|max-autotune: torch.compile(dynamic=False) of the forward and
  the loss together; --bucket N pads each batch to a multiple of N tokens so compiled
  runs see few shapes (default: pad to the longest, as Ferrotensor does);
- --fused-adamw, --attn sdpa|eager;
- per-step seconds, padded lengths and real tokens; the times to the first and the last update from $SG_T0
  (the launch time, set just before the process starts); peak memory; versions;
- --packed: padding-free training, each batch one packed row, attention through FlashAttention 4's
  variable-length kernel (flash_attn.cute), the LM head on supervised rows only.
- --dynamic: torch.compile(dynamic=True), one graph for every padded length; --compile also takes
  max-autotune-no-cudagraphs.
- --length-buckets: Ferrotensor's length-bucket batch order (#319), for length grouping on both sides.
- --skip-batches: Ferrotensor does not count a batch whose update its loss scaler skips (batches 1 and 19 of the
  shuffled order and 0 and 46 of the grouped order in the H100 runs), so its 250 updates use 252 batches; this passes over the same batches, step k then trains on
  the same 8 examples as Ferrotensor's update k.
"""

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time

T_IMPORT = time.time()

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

MASK64 = (1 << 64) - 1


def ferro_order(n, seed, epoch, lengths=None, batch_size=8):
    """ferrotensor_trainer::data::DataLoader::reset with a seed (main 36b9824). With `lengths` (each example's
    max(input, target) length), the length buckets of #319 (develop 4c7efeb): the shuffled order sorted by length
    (stable), cut into batches of `batch_size`, and the batches shuffled with the same generator."""
    s = (seed ^ ((epoch * 0x9E3779B97F4A7C15) & MASK64)) & MASK64
    state = (s + 1) & MASK64

    def shuffle(items):
        nonlocal state
        for i in range(len(items) - 1, 0, -1):
            state = (state * 6364136223846793005 + 1) & MASK64
            j = (state >> 33) % (i + 1)
            items[i], items[j] = items[j], items[i]

    idx = list(range(n))
    shuffle(idx)
    if lengths is not None:
        idx.sort(key=lambda i: lengths[i])  # stable, as sort_by_cached_key
        batches = [idx[k:k + batch_size] for k in range(0, n, batch_size)]
        shuffle(batches)
        idx = [i for b in batches for i in b]
    return idx


def build_example(tok, eos, prompt, response, max_len, chat=True):
    """The twin's build_example (same as ferrotensor_trainer::build_sft_example). Without
    `chat` (Ferrotensor's --no-chat-template, for tokenizers without ChatML such as Llama 3's):
    the prompt with the tokenizer's special tokens, then the response, and no end token."""
    if chat:
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        p = tok.encode(text, add_special_tokens=True).ids
        r = tok.encode(response, add_special_tokens=False).ids + [eos]
    else:
        p = tok.encode(prompt, add_special_tokens=True).ids
        r = tok.encode(response, add_special_tokens=False).ids
    if not p or not r or len(p) > max_len:
        return None
    full = p + r
    inputs, targets = full[:-1], full[1:]
    mask = [0] * len(targets)
    for i in range(len(p) - 1, len(targets)):
        mask[i] = 1
    inputs, targets, mask = inputs[:max_len], targets[:max_len], mask[:max_len]
    if len(inputs) < 2 or 1 not in mask:
        return None
    return inputs, targets, mask


def lr_at(step, lr, warmup, total):
    if step <= warmup:
        return lr * step / max(warmup, 1)
    floor = lr * 0.1
    progress = (step - warmup) / max(total - warmup, 1)
    return floor + (lr - floor) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def batch_tensors(examples, device, bucket, pad_id):
    n = max(len(e[0]) for e in examples)
    if bucket > 1:
        n = -(-n // bucket) * bucket
    ids = torch.full((len(examples), n), pad_id, dtype=torch.long)
    tgt = torch.zeros(len(examples), n, dtype=torch.long)
    msk = torch.zeros(len(examples), n)
    real = 0
    for i, (x, y, m) in enumerate(examples):
        ids[i, :len(x)] = torch.tensor(x)
        tgt[i, :len(y)] = torch.tensor(y)
        msk[i, :len(m)] = torch.tensor(m, dtype=torch.float)
        real += len(x)
    return ids.to(device, non_blocking=True), tgt.to(device, non_blocking=True), msk.to(device, non_blocking=True), n, real


def make_loss_fn(model, amp_dtype, dev):
    def loss_fn(ids, tgt, msk):
        with torch.autocast(dev, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            logits = model(input_ids=ids).logits.float()
        nll = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none"
        ).view(tgt.shape)
        tokens = msk.sum(dim=1)
        seq_loss = (nll * msk).sum(dim=1) / tokens.clamp(min=1)
        return seq_loss, (nll * msk).sum(), tokens.sum()
    return loss_fn


@torch.no_grad()
def heldout(loss_fn, examples, pad_id, dev):
    total, tokens = 0.0, 0.0
    for e in examples:
        ids, tgt, msk, _, _ = batch_tensors([e], dev, 1, pad_id)
        _, s, t = loss_fn(ids, tgt, msk)
        total += s.item()
        tokens += t.item()
    return total / tokens, int(tokens)


# --packed: each batch is one row of its real tokens with
# positions that restart at every sequence; attention runs on that row through FlashAttention 4's variable-length
# kernel, causal within each sequence; the LM head and the loss run on the supervised rows only, and each sequence's
# loss is still its mean over its own response tokens.
_PACKED = {}


def fa4_varlen_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """transformers' attention interface on one packed row: [1, heads, T, head size] in, [1, T, heads, head size]
    out, with the sequence bounds of the current batch (_PACKED)."""
    from flash_attn.cute import flash_attn_varlen_func
    q, k, v = (t[0].transpose(0, 1).contiguous() for t in (query, key, value))
    cu, longest = _PACKED["cu"], _PACKED["max"]
    out = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=longest,
                                 max_seqlen_k=longest, causal=True, softmax_scale=scaling)
    out = out[0] if isinstance(out, tuple) else out
    return out.unsqueeze(0), None


def register_packed_attention():
    from transformers import AttentionInterface
    AttentionInterface.register("fa4_varlen", fa4_varlen_attention)
    try:  # build no mask for the packed row: the kernel takes the sequence bounds
        from transformers import AttentionMaskInterface
        from transformers.masking_utils import flash_attention_mask
        AttentionMaskInterface.register("fa4_varlen", flash_attention_mask)
    except ImportError:
        pass
    return "fa4_varlen"


def packed_batch(examples, device):
    """One packed row of a batch: ids and positions [1, T], the supervised rows with their targets and sequence
    numbers, the sequence bounds; with the longest length and the real token count."""
    lens = [len(e[0]) for e in examples]
    ids = [t for e in examples for t in e[0]]
    pos = [i for n in lens for i in range(n)]
    tgt = [t for e in examples for t in e[1]]
    msk = [m for e in examples for m in e[2]]
    seq = [b for b, n in enumerate(lens) for _ in range(n)]
    sup = [j for j, m in enumerate(msk) if m]
    cu = [0]
    for n in lens:
        cu.append(cu[-1] + n)

    def put(x, dtype=torch.long):
        return torch.tensor(x, dtype=dtype).to(device, non_blocking=True)
    return (dict(ids=put([ids]), pos=put([pos]), sup=put(sup), tgt=put([tgt[j] for j in sup]),
                 seq=put([seq[j] for j in sup]), cu=put(cu, torch.int32), max=max(lens), n=len(examples)),
            max(lens), len(ids))


def make_packed_loss_fn(model, amp_dtype, dev):
    inner = model.get_base_model()

    def loss_fn(examples):
        b, longest, real = packed_batch(examples, dev)
        _PACKED.update(cu=b["cu"], max=b["max"])
        with torch.autocast(dev, dtype=amp_dtype):
            hidden = inner.model(input_ids=b["ids"], position_ids=b["pos"], use_cache=False).last_hidden_state[0]
            logits = inner.lm_head(hidden.index_select(0, b["sup"])).float()
        nll = torch.nn.functional.cross_entropy(logits, b["tgt"], reduction="none")
        sums = torch.zeros(b["n"], device=nll.device).index_add_(0, b["seq"], nll)
        tokens = torch.zeros(b["n"], device=nll.device).index_add_(0, b["seq"], torch.ones_like(nll))
        return sums / tokens.clamp(min=1), nll.sum(), tokens.sum(), longest, real
    return loss_fn


@torch.no_grad()
def heldout_packed(loss_fn, examples):
    total, tokens = 0.0, 0.0
    for e in examples:
        _, s, t, _, _ = loss_fn([e])
        total += s.item()
        tokens += t.item()
    return total / tokens, int(tokens)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def smi(query):
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def padded_shapes(train, order, steps, batch_size, bucket):
    """One batch for each padded length among the first `steps` batches."""
    shapes = {}
    for k in range(steps):
        batch = [train[i] for i in order[k * batch_size:(k + 1) * batch_size]]
        n = max(len(e[0]) for e in batch)
        if bucket > 1:
            n = -(-n // bucket) * bucket
        shapes.setdefault(n, batch)
    return shapes


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--sched-total", type=int, default=250, help="steps of the LR schedule")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", choices=["f32", "tf32", "bf16", "fp16"], required=True)
    ap.add_argument("--base-dtype", choices=["f32", "half"], default="f32")
    ap.add_argument("--compile", choices=["none", "default", "max-autotune", "max-autotune-no-cudagraphs"],
                    default="none")
    ap.add_argument("--dynamic", action="store_true", help="torch.compile(dynamic=True): symbolic sequence length")
    ap.add_argument("--length-buckets", action="store_true", help="the batch order of Ferrotensor's length buckets "
                    "(#319, on by default for SFT on develop since 4c7efeb)")
    ap.add_argument("--skip-batches", default="", help="comma-separated 0-based batch numbers, counted across epochs, "
                    "passed over without a step: the batches whose update Ferrotensor's loss scaler skipped")
    ap.add_argument("--bucket", type=int, default=1)
    ap.add_argument("--fused-adamw", action="store_true")
    ap.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa")
    ap.add_argument("--packed", action="store_true", help="padding-free: one packed row per batch, FlashAttention 4 "
                    "variable-length attention, the LM head on supervised rows only (bf16 or fp16, eager)")
    ap.add_argument("--no-chat-template", action="store_true",
                    help="as Ferrotensor's --no-chat-template (Llama 3 has no ChatML tokens)")
    ap.add_argument("--eval", choices=["none", "after", "both"], default="none")
    ap.add_argument("--device", default="cuda", help="cpu only for a smoke test of the script")
    ap.add_argument("--limit-val", type=int, default=0, help="smoke test: evaluate this many held-out examples")
    ap.add_argument("--serve", default="", help="a directory: compile and prewarm every padded shape of the "
                    "timed steps once, then do one timed run each time a file 'go' holding a run name appears "
                    "there (summary <dir of --summary>/<name>.json, then a file 'done' holding the name; a name "
                    "ending in -q also evaluates before and after); a file 'stop' ends the server")
    ap.add_argument("--gc-off", action="store_true", help="collect, freeze and disable Python's cyclic garbage "
                    "collector before the first step: Triton unloads a kernel's CUDA module when the kernel "
                    "object is collected, and a collection during CUDA graph capture invalidates the capture "
                    "(seen with driver 620.70.10: cudaErrorStreamCaptureInvalidated)")
    ap.add_argument("--prewarm-reps", type=int, default=3, help="--serve: passes over each shape before timing "
                    "(max-autotune records its CUDA graphs on the second)")
    args = ap.parse_args()

    t0 = float(os.environ.get("SG_T0", T_IMPORT))
    torch.manual_seed(args.seed)
    if args.precision == "f32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    amp_dtype = {"f32": None, "tf32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
    if args.base_dtype == "half" and amp_dtype is None:
        ap.error("--base-dtype half needs --precision bf16 or fp16")
    load_dtype = amp_dtype if args.base_dtype == "half" else torch.float32
    if args.packed and (amp_dtype is None or args.compile != "none" or args.serve):
        ap.error("--packed needs --precision bf16 or fp16, no --compile and no --serve")

    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    eos = tok.token_to_id("<|im_end|>")
    pad_id = 0
    chat = not args.no_chat_template
    train = [e for r in read_jsonl(args.train)
             if (e := build_example(tok, eos, r["prompt"], r["response"], args.seq_len, chat))]
    val = [e for r in read_jsonl(args.val)
           if (e := build_example(tok, eos, r["prompt"], r["response"], args.seq_len, chat))]

    attn = register_packed_attention() if args.packed else args.attn
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=load_dtype, attn_implementation=attn)
    dev = args.device
    cuda = dev == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    if args.limit_val:
        val = val[:args.limit_val]
    model = model.to(dev)
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    init = [p.detach().clone() for p in params]  # every run starts from these adapters
    adapter_dtypes = sorted({str(p.dtype) for p in params})
    trainable = sum(p.numel() for p in params)

    eager_loss = make_loss_fn(model, amp_dtype, dev)
    packed_loss = make_packed_loss_fn(model, amp_dtype, dev) if args.packed else None
    step_loss = eager_loss
    if args.compile != "none":
        for name in ("recompile_limit", "cache_size_limit"):
            if hasattr(torch._dynamo.config, name):
                setattr(torch._dynamo.config, name, 64)
        step_loss = torch.compile(eager_loss, dynamic=args.dynamic,
                                  mode=None if args.compile == "default" else args.compile)

    base = {
        "framework": f"pytorch {torch.__version__} + peft",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
                     "cudnn": torch.backends.cudnn.version(),
                     "transformers": __import__("transformers").__version__, "peft": __import__("peft").__version__,
                     "triton": getattr(__import__("triton"), "__version__", None) if args.compile != "none" else None},
        "gpu": smi("name,driver_version,memory.total") if cuda else "cpu smoke test",
        "args": vars(args), "adapter_dtypes": adapter_dtypes, "trainable_params": trainable,
        "train_examples": len(train), "val_examples": len(val),
        "train_supervised_tokens": sum(sum(e[2]) for e in train),
    }
    per_epoch = len(train) // args.batch_size  # 2000 / 8: no partial batch
    lengths = [max(len(e[0]), len(e[1])) for e in train] if args.length_buckets else None
    skip = {int(x) for x in args.skip_batches.split(",") if x.strip()}
    model.train()

    def evaluate(summary, when):
        model.eval()
        if args.packed:
            loss, held_tokens = heldout_packed(packed_loss, val)
        else:
            loss, held_tokens = heldout(eager_loss, val, pad_id, dev)
        model.train()
        summary[f"heldout_loss_{when}"] = round(loss, 4)
        summary["heldout_tokens"] = held_tokens
        print(f"eval {when}: loss {loss:.4f} ({held_tokens} tokens)", flush=True)

    @torch.no_grad()
    def restore():
        for p, v in zip(params, init):
            p.copy_(v)

    def run(summary, run_t0):
        """args.steps optimizer steps from the initial adapters with a fresh optimizer and scaler."""
        restore()
        opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                                fused=True if args.fused_adamw else None)
        scaler = torch.amp.GradScaler(dev, init_scale=65536.0) if args.precision == "fp16" else None
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        step_times, step_losses, step_losses_tokw, lens, reals, loss_tokens = [], [], [], [], [], []
        first_update = None
        nb, order_epoch = 0, None  # the next batch, counted across epochs (not `g`: the LR loop below rebinds g)
        for step in range(1, args.steps + 1):
            while nb in skip:
                nb += 1
            epoch, k = divmod(nb, per_epoch)
            nb += 1
            if epoch != order_epoch:
                order, order_epoch = ferro_order(len(train), args.seed, epoch, lengths, args.batch_size), epoch
            sync()
            ts = time.perf_counter()
            batch = [train[i] for i in order[k * args.batch_size:(k + 1) * args.batch_size]]
            if args.packed:
                seq_loss, nsum, ntok, n, real = packed_loss(batch)
            else:
                ids, tgt, msk, n, real = batch_tensors(batch, dev, args.bucket, pad_id)
                if args.compile == "max-autotune":
                    torch.compiler.cudagraph_mark_step_begin()  # the last step's graph outputs are dead
                seq_loss, nsum, ntok = step_loss(ids, tgt, msk)
            loss = seq_loss.sum() / args.batch_size
            for g in opt.param_groups:
                g["lr"] = lr_at(step, args.lr, args.warmup_steps, args.sched_total)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            opt.zero_grad(set_to_none=True)
            sync()
            te = time.perf_counter()
            if first_update is None:
                first_update = time.time() - run_t0
            last_update = time.time() - run_t0  # launch to the last update
            step_times.append(te - ts)
            step_losses.append(seq_loss.detach().mean().item())
            step_losses_tokw.append(nsum.detach().item() / max(ntok.item(), 1.0))
            lens.append(n)
            reals.append(real)
            loss_tokens.append(int(ntok.item()))
            if step % 10 == 0 or step <= 3:
                print(f"{step:6d} | {step_losses[-1]:.4f} | tokw {step_losses_tokw[-1]:.4f} | {step_times[-1]:.4f} s | len {n}", flush=True)
        if cuda:
            summary["peak_gpu_memory_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
            summary["peak_gpu_memory_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
        tail = step_times[10:] if len(step_times) > 20 else step_times
        summary.update({
            "steps": args.steps,
            "time_to_first_update_s": round(first_update, 3),
            "time_to_last_update_s": round(last_update, 3),
            "seconds_per_step_median_after10": statistics.median(tail),
            "first_loss": step_losses[0], "final_loss": step_losses[-1],
            "scaler_scale": scaler.get_scale() if scaler is not None else None,
            "step_seconds": step_times, "step_losses": step_losses, "step_losses_tokw": step_losses_tokw,
            "padded_len": lens, "real_tokens": reals, "loss_tokens": loss_tokens,
        })
        print(f"median {summary['seconds_per_step_median_after10']:.4f} s/step, first update {first_update:.1f} s, "
              f"peak alloc {summary.get('peak_gpu_memory_allocated_mib')} MiB", flush=True)

    if args.gc_off:
        gc.collect()
        gc.freeze()
        gc.disable()
    if not args.serve:
        summary = dict(base)
        if args.eval == "both":
            evaluate(summary, "before")
        run(summary, t0)
        if args.eval in ("after", "both"):
            evaluate(summary, "after")
        write_json(args.summary, summary)
        print(f"summary {args.summary}", flush=True)
        return

    # Server: compile every padded shape of the timed steps first, so no timed step compiles;
    # the gradients of the prewarm passes are dropped and no optimizer step is taken.
    d = args.serve
    os.makedirs(d, exist_ok=True)
    shapes = padded_shapes(train, ferro_order(len(train), args.seed, 0, lengths, args.batch_size), min(args.steps, per_epoch),
                           args.batch_size, args.bucket)
    tw = time.time()
    for n, batch in sorted(shapes.items()):
        for _ in range(args.prewarm_reps):
            ids, tgt, msk, _, _ = batch_tensors(batch, dev, args.bucket, pad_id)
            if args.compile == "max-autotune":
                torch.compiler.cudagraph_mark_step_begin()
            seq_loss, _, _ = step_loss(ids, tgt, msk)
            (seq_loss.sum() / args.batch_size).backward()
            for p in params:
                p.grad = None
        sync()
        print(f"prewarm: len {n} done {time.time() - tw:.1f} s after the start of the prewarm", flush=True)
    server = dict(base, server={"prewarm_s": round(time.time() - tw, 3), "shapes": sorted(shapes),
                                "ready_after_s": round(time.time() - t0, 3)})
    write_json(args.summary, server)
    write_json(os.path.join(d, "ready"), server["server"])
    print(f"ready after {server['server']['ready_after_s']:.1f} s (prewarm {server['server']['prewarm_s']:.1f} s)", flush=True)
    out_dir = os.path.dirname(args.summary)
    while not os.path.exists(os.path.join(d, "stop")):
        go = os.path.join(d, "go")
        if not os.path.exists(go):
            time.sleep(0.05)
            continue
        with open(go) as f:
            name = f.read().strip()
        os.remove(go)
        print(f"== {name}", flush=True)
        status = name
        try:
            summary = dict(base, served=True, server=server["server"])
            restore()
            if name.endswith("-q"):
                evaluate(summary, "before")
            run(summary, time.time())
            if name.endswith("-q"):
                evaluate(summary, "after")
            write_json(os.path.join(out_dir, name + ".json"), summary)
        except Exception as e:  # noqa: BLE001 - report and keep serving
            import traceback
            traceback.print_exc()
            status = f"error {name}: {e!r}"
        with open(os.path.join(d, "done.tmp"), "w") as f:
            f.write(status + "\n")
        os.replace(os.path.join(d, "done.tmp"), os.path.join(d, "done"))
    print("stop", flush=True)


if __name__ == "__main__":
    main()
