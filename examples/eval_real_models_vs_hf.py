"""End-to-end comparison on real HuggingFace models (`SmolLM2-135M-Instruct`, `Llama-3.2-1B`)
evaluating WikiText-2 Perplexity (PPL), Next-Token Accuracy, Top-1 Agreement, and Prefill/Decode rates
comparing Compiled Fused Markdown Kernels vs HuggingFace PyTorch Metal (`mps`) FP32 & FP16."""

from __future__ import annotations

import argparse
import gc
import glob
import math
import os
from pathlib import Path
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from fused_kernel.compiler import FusedKernelCompiler

ROOT = Path(__file__).resolve().parents[1]
HF_HUB = Path(os.path.expanduser("~/.cache/huggingface/hub"))


def find_snapshot(repo_dir_name: str) -> Path:
    snaps = sorted((HF_HUB / repo_dir_name / "snapshots").glob("*"))
    if not snaps:
        raise FileNotFoundError(f"No cached snapshot found for {repo_dir_name}")
    return snaps[-1]


def load_wikitext_tokens(tokenizer, total_tokens_needed: int, split: str = "test") -> tuple[torch.Tensor, int]:
    pq_files = sorted(glob.glob(str(HF_HUB / f"datasets--wikitext/snapshots/*/*/*{split}*.parquet")))
    if not pq_files:
        pq_files = sorted(glob.glob(str(HF_HUB / "datasets--wikitext/snapshots/*/*/*.parquet")))
    table = pq.read_table(pq_files[0])
    joined = "\n\n".join(t for t in table["text"].to_pylist() if t.strip())
    ids = tokenizer.encode(joined, add_special_tokens=False)
    if len(ids) < total_tokens_needed:
        raise RuntimeError(f"WikiText {split} has only {len(ids)} tokens, need {total_tokens_needed}")
    sliced = ids[:total_tokens_needed]
    decoded_bytes = len(tokenizer.decode(sliced, skip_special_tokens=False).encode("utf-8"))
    return torch.tensor(sliced, dtype=torch.long), max(1, decoded_bytes)


class CompiledLlamaRunner:
    """Runs real HuggingFace CausalLMs (Llama, SmolLM2, TinyLlama, Qwen2/2.5, Phi-3/3.5) using compiled single-layer fused Markdown kernels."""

    def __init__(
        self,
        hf_model,
        fns: dict[str, object],
        dtype: torch.dtype = torch.float32,
        free_hf_model: bool = False,
    ) -> None:
        cfg = hf_model.config
        self.torch_dtype = dtype
        self.num_layers = int(cfg.num_hidden_layers)
        self.hidden = int(cfg.hidden_size)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(getattr(cfg, "num_key_value_heads", self.num_heads))
        self.head_dim = int(getattr(cfg, "head_dim", None) or (self.hidden // self.num_heads))
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.eps = float(cfg.rms_norm_eps)
        self.inv_sqrt_d = 1.0 / math.sqrt(self.head_dim)

        self.fn_prefill_layer = fns["llama_fused_prefill_layer"]
        self.fn_prefill_bias_layer = fns["llama_fused_prefill_bias_layer"]
        self.fn_decode_layer = fns["llama_fused_decode_layer"]
        self.fn_decode_bias_layer = fns["llama_fused_decode_bias_layer"]
        self.fn_lm_head = fns["llama_lm_head"]

        # Extract exact RoPE cos/sin using HF's own rotary_emb (supports Llama3 scaling, Qwen2, LongRoPE)
        max_pos = 2048
        with torch.no_grad():
            dummy = torch.zeros((1, max_pos, self.head_dim), dtype=torch.float32)
            pos_ids = torch.arange(max_pos, dtype=torch.long).unsqueeze(0)
            cos_full, sin_full = hf_model.model.rotary_emb(dummy.cpu(), pos_ids)
        half = self.head_dim // 2
        self.cos_all = cos_full[0, :, :half].detach().cpu().to(dtype).contiguous()
        self.sin_all = sin_full[0, :, :half].detach().cpu().to(dtype).contiguous()

        sd = hf_model.state_dict()
        self.embed_tokens = sd["model.embed_tokens.weight"].detach().cpu().to(dtype).contiguous().clone()
        self.final_norm_w = sd["model.norm.weight"].detach().cpu().to(dtype).contiguous().clone()
        if "lm_head.weight" in sd:
            lm_w = sd["lm_head.weight"].detach().cpu().to(dtype)
            self.lm_w_t = lm_w.t().contiguous()
        else:
            self.lm_w_t = self.embed_tokens.t().contiguous()

        self.has_qkv_bias = "model.layers.0.self_attn.q_proj.bias" in sd
        hq = self.num_heads * self.head_dim
        hkv = self.num_kv_heads * self.head_dim

        self.layers = []
        for idx in range(self.num_layers):
            p = f"model.layers.{idx}"
            if f"{p}.self_attn.qkv_proj.weight" in sd:
                qkv_w = sd[f"{p}.self_attn.qkv_proj.weight"].detach().cpu().to(dtype)
                wq_w, wk_w, wv_w = qkv_w.split([hq, hkv, hkv], dim=0)
                gu_w = sd[f"{p}.mlp.gate_up_proj.weight"].detach().cpu().to(dtype)
                inter_d = gu_w.shape[0] // 2
                wg_w, wu_w = gu_w.split([inter_d, inter_d], dim=0)
            else:
                wq_w = sd[f"{p}.self_attn.q_proj.weight"].detach().cpu().to(dtype)
                wk_w = sd[f"{p}.self_attn.k_proj.weight"].detach().cpu().to(dtype)
                wv_w = sd[f"{p}.self_attn.v_proj.weight"].detach().cpu().to(dtype)
                wg_w = sd[f"{p}.mlp.gate_proj.weight"].detach().cpu().to(dtype)
                wu_w = sd[f"{p}.mlp.up_proj.weight"].detach().cpu().to(dtype)

            layer_dict = {
                "in_norm_w": sd[f"{p}.input_layernorm.weight"].detach().cpu().to(dtype).contiguous().clone(),
                "wq": wq_w.t().contiguous(),
                "wk": wk_w.t().contiguous(),
                "wv": wv_w.t().contiguous(),
                "wo": sd[f"{p}.self_attn.o_proj.weight"].detach().cpu().to(dtype).t().contiguous(),
                "post_norm_w": sd[f"{p}.post_attention_layernorm.weight"].detach().cpu().to(dtype).contiguous().clone(),
                "w_gate": wg_w.t().contiguous(),
                "w_up": wu_w.t().contiguous(),
                "w_down": sd[f"{p}.mlp.down_proj.weight"].detach().cpu().to(dtype).t().contiguous(),
            }
            if self.has_qkv_bias:
                layer_dict["bq"] = sd[f"{p}.self_attn.q_proj.bias"].detach().cpu().to(dtype).contiguous().clone()
                layer_dict["bk"] = sd[f"{p}.self_attn.k_proj.bias"].detach().cpu().to(dtype).contiguous().clone()
                layer_dict["bv"] = sd[f"{p}.self_attn.v_proj.bias"].detach().cpu().to(dtype).contiguous().clone()
            self.layers.append(layer_dict)
            if free_hf_model:
                for param in hf_model.model.layers[idx].parameters():
                    param.data = torch.empty(0)
        if free_hf_model:
            for param in hf_model.parameters():
                param.data = torch.empty(0)
            gc.collect()

    def forward_prefill(
        self,
        input_ids: torch.Tensor,
        max_cache_len: int | None = None,
        return_all_logits: bool = True,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        seq_len = int(input_ids.shape[0])
        alloc_len = max_cache_len or seq_len
        x = F.embedding(input_ids.cpu(), self.embed_tokens).contiguous()
        cos_t = self.cos_all[:seq_len].contiguous()
        sin_t = self.sin_all[:seq_len].contiguous()

        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        d = self.head_dim
        out_layer = torch.empty((seq_len, self.hidden), dtype=self.torch_dtype)

        for lw in self.layers:
            layer_k_cache = torch.empty((self.num_kv_heads, alloc_len, d), dtype=self.torch_dtype)
            layer_v_cache = torch.empty((self.num_kv_heads, alloc_len, d), dtype=self.torch_dtype)
            if self.has_qkv_bias:
                self.fn_prefill_bias_layer(
                    x, lw["in_norm_w"], lw["wq"], lw["wk"], lw["wv"],
                    lw["bq"], lw["bk"], lw["bv"],
                    cos_t, sin_t, lw["wo"], lw["post_norm_w"],
                    lw["w_gate"], lw["w_up"], lw["w_down"],
                    out=out_layer,
                    k_rot_out=layer_k_cache[:, :seq_len],
                    v_out=layer_v_cache[:, :seq_len],
                    eps=self.eps,
                    inv_sqrt_d=self.inv_sqrt_d,
                )
            else:
                self.fn_prefill_layer(
                    x, lw["in_norm_w"], lw["wq"], lw["wk"], lw["wv"],
                    cos_t, sin_t, lw["wo"], lw["post_norm_w"],
                    lw["w_gate"], lw["w_up"], lw["w_down"],
                    out=out_layer,
                    k_rot_out=layer_k_cache[:, :seq_len],
                    v_out=layer_v_cache[:, :seq_len],
                    eps=self.eps,
                    inv_sqrt_d=self.inv_sqrt_d,
                )
            kv_caches.append((layer_k_cache, layer_v_cache))
            x, out_layer = out_layer, x

        x_last = x if return_all_logits else x[-1:].contiguous()
        logits = self.fn_lm_head(x_last, self.final_norm_w, self.lm_w_t, eps=self.eps)
        return logits, kv_caches

    def forward_decode_step(
        self,
        token_id: int,
        pos: int,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        x = self.embed_tokens[token_id:token_id + 1].clone()
        cos_s = self.cos_all[pos:pos + 1].contiguous()
        sin_s = self.sin_all[pos:pos + 1].contiguous()
        out_layer = torch.empty((1, self.hidden), dtype=self.torch_dtype)

        for layer_idx, lw in enumerate(self.layers):
            lk, lv = kv_caches[layer_idx]
            if self.has_qkv_bias:
                self.fn_decode_bias_layer(
                    x, lw["in_norm_w"], lw["wq"], lw["wk"], lw["wv"],
                    lw["bq"], lw["bk"], lw["bv"],
                    cos_s, sin_s, lk[:, :pos], lv[:, :pos],
                    lw["wo"], lw["post_norm_w"],
                    lw["w_gate"], lw["w_up"], lw["w_down"],
                    out=out_layer,
                    k_rot_out=lk[:, pos:pos + 1],
                    v_out=lv[:, pos:pos + 1],
                    eps=self.eps,
                    inv_sqrt_d=self.inv_sqrt_d,
                )
            else:
                self.fn_decode_layer(
                    x, lw["in_norm_w"], lw["wq"], lw["wk"], lw["wv"],
                    cos_s, sin_s, lk[:, :pos], lv[:, :pos],
                    lw["wo"], lw["post_norm_w"],
                    lw["w_gate"], lw["w_up"], lw["w_down"],
                    out=out_layer,
                    k_rot_out=lk[:, pos:pos + 1],
                    v_out=lv[:, pos:pos + 1],
                    eps=self.eps,
                    inv_sqrt_d=self.inv_sqrt_d,
                )
            x, out_layer = out_layer, x

        return self.fn_lm_head(x, self.final_norm_w, self.lm_w_t, eps=self.eps)


@torch.no_grad()
def evaluate_single_backend_ppl(model_or_runner, is_fused: bool, device: str, chunks: list[torch.Tensor], total_bytes: int, ref_logps: list[tuple[torch.Tensor, torch.Tensor]] | None = None):
    nll_sum = 0.0
    t1, t5 = 0, 0
    kl_sum = 0.0
    total_preds = 0
    saved_refs: list[tuple[torch.Tensor, torch.Tensor]] = []

    for idx, seq in enumerate(chunks):
        targets = seq[1:]
        logits = model_or_runner.forward_prefill(seq, return_all_logits=True)[0].float() if is_fused else model_or_runner(seq.unsqueeze(0).to(device)).logits[0, :-1, :].float().cpu()
        if is_fused:
            logits = logits[:-1, :]
        else:
            if device == "mps":
                torch.mps.synchronize()
        logp = F.log_softmax(logits, dim=-1)
        nll_sum += float(F.nll_loss(logp, targets, reduction="sum").item())
        t1 += int((logits.argmax(dim=-1) == targets).sum().item())
        t5 += int((logits.topk(5, dim=-1).indices == targets.unsqueeze(-1)).any(dim=-1).sum().item())
        if ref_logps is None:
            saved_refs.append((logp, logp.exp()))
        else:
            logp_32, p_32 = ref_logps[idx]
            kl_sum += float((p_32 * (logp_32 - logp)).sum().item())
        total_preds += int(targets.numel())

    ln2 = math.log(2.0)
    metrics = {
        "ppl": math.exp(nll_sum / total_preds),
        "nll": nll_sum / total_preds,
        "bpb": nll_sum / (ln2 * total_bytes),
        "top1_acc": 100.0 * t1 / total_preds,
        "top5_acc": 100.0 * t5 / total_preds,
        "kl_div": 0.0 if ref_logps is None else (kl_sum / total_preds),
    }
    return metrics, saved_refs


@torch.no_grad()
def evaluate_benchmark_metrics(
    hf_fp32_cpu,
    hf_fp16_mps,
    fused_runner: CompiledLlamaRunner,
    chunks: list[torch.Tensor],
    total_bytes: int,
) -> dict[str, dict[str, float]]:
    nll_fp32, nll_fp16, nll_fused = 0.0, 0.0, 0.0
    t1_32, t5_32, t1_16, t5_16, t1_f, t5_f = 0, 0, 0, 0, 0, 0
    kl_16, kl_f = 0.0, 0.0
    total_preds = 0

    for seq in chunks:
        targets = seq[1:]

        logits_32 = hf_fp32_cpu(seq.unsqueeze(0)).logits[0, :-1, :].float()
        logp_32 = F.log_softmax(logits_32, dim=-1)
        p_32 = logp_32.exp()
        nll_fp32 += float(F.nll_loss(logp_32, targets, reduction="sum").item())
        t1_32 += int((logits_32.argmax(dim=-1) == targets).sum().item())
        t5_32 += int((logits_32.topk(5, dim=-1).indices == targets.unsqueeze(-1)).any(dim=-1).sum().item())

        if hf_fp16_mps is not None:
            logits_16 = hf_fp16_mps(seq.unsqueeze(0).to("mps")).logits[0, :-1, :].float().cpu()
            torch.mps.synchronize()
            logp_16 = F.log_softmax(logits_16, dim=-1)
            nll_fp16 += float(F.nll_loss(logp_16, targets, reduction="sum").item())
            t1_16 += int((logits_16.argmax(dim=-1) == targets).sum().item())
            t5_16 += int((logits_16.topk(5, dim=-1).indices == targets.unsqueeze(-1)).any(dim=-1).sum().item())
            kl_16 += float((p_32 * (logp_32 - logp_16)).sum().item())

        logits_fused, _ = fused_runner.forward_prefill(seq, return_all_logits=True)
        logits_fused = logits_fused[:-1, :]
        logp_f = F.log_softmax(logits_fused, dim=-1)
        nll_fused += float(F.nll_loss(logp_f, targets, reduction="sum").item())
        t1_f += int((logits_fused.argmax(dim=-1) == targets).sum().item())
        t5_f += int((logits_fused.topk(5, dim=-1).indices == targets.unsqueeze(-1)).any(dim=-1).sum().item())
        kl_f += float((p_32 * (logp_32 - logp_f)).sum().item())

        total_preds += int(targets.numel())

    ln2 = math.log(2.0)
    out = {
        "HF PyTorch (CPU fp32)": {
            "ppl": math.exp(nll_fp32 / total_preds),
            "nll": nll_fp32 / total_preds,
            "bpb": nll_fp32 / (ln2 * total_bytes),
            "top1_acc": 100.0 * t1_32 / total_preds,
            "top5_acc": 100.0 * t5_32 / total_preds,
            "kl_div": 0.0,
        },
    }
    if hf_fp16_mps is not None:
        out["HF PyTorch (MPS fp16)"] = {
            "ppl": math.exp(nll_fp16 / total_preds),
            "nll": nll_fp16 / total_preds,
            "bpb": nll_fp16 / (ln2 * total_bytes),
            "top1_acc": 100.0 * t1_16 / total_preds,
            "top5_acc": 100.0 * t5_16 / total_preds,
            "kl_div": kl_16 / total_preds,
        }
    out["Compiled Fused MD (f32)"] = {
        "ppl": math.exp(nll_fused / total_preds),
        "nll": nll_fused / total_preds,
        "bpb": nll_fused / (ln2 * total_bytes),
        "top1_acc": 100.0 * t1_f / total_preds,
        "top5_acc": 100.0 * t5_f / total_preds,
        "kl_div": kl_f / total_preds,
    }
    return out


@torch.no_grad()
def benchmark_prefill_and_decode(
    hf_model_dev,
    device: str,
    prompt_ids: torch.Tensor,
    gen_len: int,
    trials: int,
) -> tuple[float, float, list[int]]:
    p_in = prompt_ids.unsqueeze(0).to(device)
    prompt_len = int(prompt_ids.shape[0])

    # Warmup
    out = hf_model_dev(p_in, use_cache=True)
    nxt = out.logits[:, -1:, :].argmax(dim=-1)
    past = out.past_key_values
    for _ in range(max(1, gen_len // 4)):
        out = hf_model_dev(nxt, past_key_values=past, use_cache=True)
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        past = out.past_key_values
    if device == "mps":
        torch.mps.synchronize()

    prefill_times, decode_times = [], []
    last_tokens: list[int] = []
    for _ in range(trials):
        if device == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        out = hf_model_dev(p_in, use_cache=True)
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        past = out.past_key_values
        if device == "mps":
            torch.mps.synchronize()
        prefill_times.append(time.perf_counter() - t0)

        toks = [int(nxt.item())]
        t1 = time.perf_counter()
        for _ in range(gen_len - 1):
            out = hf_model_dev(nxt, past_key_values=past, use_cache=True)
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            past = out.past_key_values
            toks.append(int(nxt.item()))
        if device == "mps":
            torch.mps.synchronize()
        decode_times.append(time.perf_counter() - t1)
        last_tokens = toks

    prefill_s = sorted(prefill_times)[len(prefill_times) // 2]
    decode_s = sorted(decode_times)[len(decode_times) // 2]
    ttft_ms = prefill_s * 1000.0
    decode_tok_s = max(1, gen_len - 1) / decode_s
    return ttft_ms, decode_tok_s, last_tokens


def benchmark_fused_prefill_and_decode(
    fused_runner: CompiledLlamaRunner,
    prompt_ids: torch.Tensor,
    gen_len: int,
    trials: int,
) -> tuple[float, float, list[int]]:
    prompt_len = int(prompt_ids.shape[0])
    max_seq = prompt_len + gen_len + 2

    # Warmup
    logits_p, kvs = fused_runner.forward_prefill(prompt_ids, max_cache_len=max_seq, return_all_logits=False)
    tok = int(logits_p[0].argmax().item())
    for step in range(min(4, gen_len - 1)):
        logits_d = fused_runner.forward_decode_step(tok, prompt_len + step, kvs)
        tok = int(logits_d[0].argmax().item())

    prefill_times, decode_times = [], []
    last_tokens: list[int] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        logits_p, kvs = fused_runner.forward_prefill(prompt_ids, max_cache_len=max_seq, return_all_logits=False)
        tok = int(logits_p[0].argmax().item())
        prefill_times.append(time.perf_counter() - t0)

        toks = [tok]
        t1 = time.perf_counter()
        for step in range(gen_len - 1):
            logits_d = fused_runner.forward_decode_step(tok, prompt_len + step, kvs)
            tok = int(logits_d[0].argmax().item())
            toks.append(tok)
        decode_times.append(time.perf_counter() - t1)
        last_tokens = toks

    prefill_s = sorted(prefill_times)[len(prefill_times) // 2]
    decode_s = sorted(decode_times)[len(decode_times) // 2]
    return prefill_s * 1000.0, max(1, gen_len - 1) / decode_s, last_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Real HF LLM evaluation: PPL, accuracy, prefill & decode rates.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "models--Qwen--Qwen2.5-0.5B",
            "models--Qwen--Qwen2.5-1.5B",
            "models--TinyLlama--TinyLlama-1.1B-Chat-v1.0",
            "models--HuggingFaceTB--SmolLM2-1.7B",
            "models--Qwen--Qwen2.5-3B",
            "models--microsoft--Phi-3.5-mini-instruct",
        ],
    )
    parser.add_argument("--arch", default=str(ROOT / "configs" / "apple_m4_neon.json"))
    parser.add_argument("--cpu-only", action="store_true", help="Skip MPS baselines (e.g. for Intel i7 AVX evaluation).")
    parser.add_argument("--with-compile", action="store_true", help="Also benchmark torch.compile baselines.")
    parser.add_argument("--with-f16", action="store_true", help="Also compile and benchmark Fused MD (f16) runtime.")
    parser.add_argument("--ppl-seq-len", type=int, default=128)
    parser.add_argument("--ppl-chunks", type=int, default=4)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--gen-len", type=int, default=32)
    parser.add_argument("--trials", type=int, default=2)
    args = parser.parse_args()

    use_mps = (not args.cpu_only) and torch.backends.mps.is_available()

    arch_path = Path(args.arch)
    compiler = FusedKernelCompiler.from_arch_file(arch_path)
    full_layer_names = (
        "llama_fused_prefill_layer",
        "llama_fused_prefill_bias_layer",
        "llama_fused_decode_layer",
        "llama_fused_decode_bias_layer",
        "llama_lm_head",
    )
    t0 = time.perf_counter()
    fns: dict[str, object] = {}
    for kname in full_layer_names:
        ck = compiler.compile_markdown(
            ROOT / "kernels" / "llama_fused.md",
            ROOT / "build" / f"llama_eval_{arch_path.stem}_f32",
            kernel_name=kname,
        )[0]
        fns[ck.name] = ck.load_python_callable()
    print(f"Compiled {len(fns)} single-layer fused Markdown kernels (f32) for `{arch_path.stem}` in {(time.perf_counter() - t0) * 1000:.1f} ms")

    fns_f16: dict[str, object] = {}
    if args.with_f16:
        t0_16 = time.perf_counter()
        for kname in full_layer_names:
            ck16 = compiler.compile_markdown(
                ROOT / "kernels" / "llama_fused.md",
                ROOT / "build" / f"llama_eval_{arch_path.stem}_f16",
                kernel_name=kname,
                dtype="f16",
            )[0]
            fns_f16[ck16.name] = ck16.load_python_callable()
        print(f"Compiled {len(fns_f16)} single-layer fused Markdown kernels (f16) for `{arch_path.stem}` in {(time.perf_counter() - t0_16) * 1000:.1f} ms")

    for repo_dir in args.models:
        snap = find_snapshot(repo_dir)
        pretty_name = repo_dir.replace("models--", "").replace("--", "/")
        print(f"\n================================================================================")
        print(f"Model: {pretty_name}")
        tokenizer = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        need_toks = max(args.ppl_seq_len * args.ppl_chunks, args.prompt_len + 16)
        wt_ids, wt_bytes = load_wikitext_tokens(tokenizer, need_toks, split="test")
        chunks = [
            wt_ids[i * args.ppl_seq_len:(i + 1) * args.ppl_seq_len]
            for i in range(args.ppl_chunks)
        ]
        prompt_ids = wt_ids[:args.prompt_len]

        ppl_res: dict[str, dict[str, float]] = {}
        rows: list[tuple[str, float, float]] = []

        # 1) HF PyTorch CPU FP32 (sequentially to fit 3B-3.8B models inside 24 GB unified memory)
        hf_fp32_cpu = AutoModelForCausalLM.from_pretrained(
            snap, local_files_only=True, dtype=torch.float32
        ).eval()
        num_params = sum(p.numel() for p in hf_fp32_cpu.parameters())
        ppl_cpu, ref_logps = evaluate_single_backend_ppl(hf_fp32_cpu, False, "cpu", chunks, wt_bytes, None)
        ppl_res["HF PyTorch (CPU fp32)"] = ppl_cpu

        p32_cpu, d32_cpu, _ = benchmark_prefill_and_decode(
            hf_fp32_cpu, "cpu", prompt_ids, args.gen_len, args.trials
        )
        rows.append(("HF PyTorch (CPU fp32 eager)", p32_cpu, d32_cpu))

        if args.with_compile:
            try:
                comp_cpu = torch.compile(hf_fp32_cpu)
                pc_cpu, dc_cpu, _ = benchmark_prefill_and_decode(
                    comp_cpu, "cpu", prompt_ids, args.gen_len, args.trials
                )
                rows.append(("HF PyTorch (CPU compile)", pc_cpu, dc_cpu))
                del comp_cpu
            except Exception as exc:
                print(f"  [note] torch.compile CPU skipped: {exc}")

        # 2) Extract fused runner weights & free HF CPU model immediately to minimize peak RAM
        fused_runner = CompiledLlamaRunner(hf_fp32_cpu, fns, dtype=torch.float32, free_hf_model=True)
        del hf_fp32_cpu
        gc.collect()

        ppl_fused, _ = evaluate_single_backend_ppl(fused_runner, True, "cpu", chunks, wt_bytes, ref_logps)
        ppl_res["Compiled Fused MD (f32)"] = ppl_fused
        pf, df, _ = benchmark_fused_prefill_and_decode(
            fused_runner, prompt_ids, args.gen_len, args.trials
        )
        rows.append(("Compiled Fused MD (f32)", pf, df))

        del fused_runner
        gc.collect()

        if args.with_f16:
            hf_fp16_cpu = AutoModelForCausalLM.from_pretrained(
                snap, local_files_only=True, dtype=torch.float16
            ).eval()
            fused_runner_16 = CompiledLlamaRunner(hf_fp16_cpu, fns_f16, dtype=torch.float16, free_hf_model=True)
            del hf_fp16_cpu
            gc.collect()
            ppl_fused_16, _ = evaluate_single_backend_ppl(fused_runner_16, True, "cpu", chunks, wt_bytes, ref_logps)
            ppl_res["Compiled Fused MD (f16)"] = ppl_fused_16
            pf16, df16, _ = benchmark_fused_prefill_and_decode(
                fused_runner_16, prompt_ids, args.gen_len, args.trials
            )
            rows.append(("Compiled Fused MD (f16)", pf16, df16))
            del fused_runner_16
            gc.collect()

        # 3) HF PyTorch MPS (fp16 always; fp32 when <= 2.2B params so 24GB unified RAM doesn't swap)
        if use_mps:
            hf_fp16_mps = AutoModelForCausalLM.from_pretrained(
                snap, local_files_only=True, dtype=torch.float16
            ).eval().to("mps")
            ppl_mps16, _ = evaluate_single_backend_ppl(hf_fp16_mps, False, "mps", chunks, wt_bytes, ref_logps)
            ppl_res["HF PyTorch (MPS fp16)"] = ppl_mps16
            p16_mps, d16_mps, _ = benchmark_prefill_and_decode(
                hf_fp16_mps, "mps", prompt_ids, args.gen_len, args.trials
            )
            rows.append(("HF PyTorch (MPS fp16)", p16_mps, d16_mps))
            del hf_fp16_mps
            torch.mps.empty_cache()
            gc.collect()

            if num_params <= 2.2e9:
                hf_fp32_mps = AutoModelForCausalLM.from_pretrained(
                    snap, local_files_only=True, dtype=torch.float32
                ).eval().to("mps")
                p32_mps, d32_mps, _ = benchmark_prefill_and_decode(
                    hf_fp32_mps, "mps", prompt_ids, args.gen_len, args.trials
                )
                rows.append(("HF PyTorch (MPS fp32)", p32_mps, d32_mps))
                del hf_fp32_mps
                torch.mps.empty_cache()
                gc.collect()

        del ref_logps
        gc.collect()

        print(f"WikiText-2 Test Benchmark ({args.ppl_chunks} x {args.ppl_seq_len} = {args.ppl_chunks * (args.ppl_seq_len - 1)} predictions, {wt_bytes} bytes):")
        print(f"  {'Backend':<28} | {'PPL':>8} | {'BPB':>6} | {'NLL':>6} | {'Top-1 Acc':>9} | {'Top-5 Acc':>9} | {'KL vs FP32':>10}")
        print(f"  {'-' * 92}")
        for bname in ("HF PyTorch (CPU fp32)", "HF PyTorch (MPS fp16)", "Compiled Fused MD (f32)", "Compiled Fused MD (f16)"):
            if bname not in ppl_res:
                continue
            metrics = ppl_res[bname]
            print(
                f"  {bname:<28} | {metrics['ppl']:>8.3f} | {metrics['bpb']:>6.3f} | {metrics['nll']:>6.3f} | "
                f"{metrics['top1_acc']:>8.2f}% | {metrics['top5_acc']:>8.2f}% | {metrics['kl_div']:>10.2e}"
            )

        print(f"\nTTFT & Decode Benchmark (prompt_len={args.prompt_len}, gen_len={args.gen_len}):")
        print(f"  {'Backend':<28} | {'TTFT (ms)':>11} | {'Decode tok/s':>12} | {'Decode ms/tok':>13}")
        print(f"  {'-' * 73}")
        for label, ttft_ms, dc_r in rows:
            print(
                f"  {label:<28} | {ttft_ms:>8.2f} ms | {dc_r:>12.1f} | {1000.0 / dc_r:>10.2f} ms"
            )


if __name__ == "__main__":
    main()
