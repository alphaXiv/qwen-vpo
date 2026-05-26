# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "unsloth",
#   "vllm==0.15.1",
#   "transformers==4.56.2",
#   "trl==0.22.2",
#   "datasets",
#   "pandas",
#   "numpy",
#   "pyarrow",
#   "torchvision",
#   "bitsandbytes",
#   "xformers",
#   "torchao>=0.16.0",
#   "safetensors",
#   "wandb",
#   "matplotlib",
# ]
# ///
#
# VPO: Vector Policy Optimization (Bahlous-Boldi et al., MIT Improbable AI Lab)
# "Training for Diversity Improves Test-Time Search."
#
# This is a sibling of qwen-maxrl.py that trains the same Qwen3 stack with VPO
# on the ToolRL function-calling task instead of MaxRL on GSM8K.
#
# VPO = two ingredients layered on top of vanilla GRPO, both living entirely in
# the prompt + reward function (no advantage-estimator surgery needed):
#
#   1. Multi-answer chains: each rollout asks the model to emit M candidate
#      answers in one autoregressive pass, separated by a delimiter. Later
#      candidates attend to earlier ones, giving in-context exploration. One
#      rollout == one TRL "completion" == one candidate *set* S.
#
#   2. Set-level stochastic scalarization: the per-task reward is vector-valued
#      r(x, y) in R^d. For each rollout we score the *set* by
#          R(S) = E_{w ~ Dir(1)} [ max_{y in S} w . r(x, y) ]
#      estimated with K Monte-Carlo weight draws. A set that collapses to
#      near-duplicates only wins under a narrow slice of the simplex; a set
#      spanning the Pareto frontier wins across many w. This scalar R(S) is
#      returned per completion, and GRPO's group-relative advantage then applies
#      it uniformly to every token in the rollout -- exactly the standard path.
#
# ToolRL reward vector (d=4), all in [0, 1], ported from
# ToolRL/verl/utils/reward_score/rlla.py:
#   r0 = format      (binary: structure matches the expected think/tool/response)
#   r1 = tool-name    F1-style overlap
#   r2 = param-name   F1-style overlap
#   r3 = param-value  correctness fraction
# These are the genuinely-distinct components VPO needs; collinear components
# (the paper's UltraFeedback regime) collapse VPO back to scalar GRPO.

import os

os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")

REPORT_TO = os.environ.get("REPORT_TO", "wandb")
ARTIFACTS_DIR = os.environ.get("ARTIFACTS_DIR", os.path.join(os.getcwd(), ".openresearch", "artifacts"))
LORA_DIR = os.path.join(ARTIFACTS_DIR, "vpo_saved_lora")
OUTPUT_DIR = os.path.join(ARTIFACTS_DIR, "outputs_vpo")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# VPO hyperparameters.
VPO_M = int(os.environ.get("VPO_M", "3"))            # candidates per multi-answer chain
VPO_K = int(os.environ.get("VPO_K", "16"))           # Dirichlet weight draws for the MC estimate
VPO_ALPHA = float(os.environ.get("VPO_ALPHA", "1.0"))  # Dir(alpha) concentration (1.0 == uniform simplex)
VPO_DELIM = os.environ.get("VPO_DELIM", "<NEXT_ANSWER>")
REWARD_DIM = 4

from unsloth import FastLanguageModel

import re
import gc
import json
from collections import Counter

import torch
import numpy as np
import pandas as pd
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer, SFTTrainer, SFTConfig
from vllm import SamplingParams
from safetensors import safe_open


max_seq_length = int(os.environ.get("MAX_SEQ_LEN", "4096"))
lora_rank = 16

# VPO uses an instruction-tuned base so the multi-answer/tool format is followed
# directly from the system prompt -- this avoids needing a bespoke SFT warmup in
# the multi-answer format (which qwen-maxrl.py does for the math task).
MODEL_NAME = os.environ.get("VPO_MODEL", "unsloth/Qwen3-1.7B")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=max_seq_length,
    load_in_4bit=False,
    fast_inference=True,
    max_lora_rank=lora_rank,
    gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", 0.9)),
)

model = FastLanguageModel.get_peft_model(
    model,
    r=lora_rank,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=lora_rank * 2,
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)


# ---------------------------------------------------------------------------
# SFT warmup: teach the multi-answer <NEXT_ANSWER> chain format BEFORE GRPO.
# Without this, Qwen3-1.7B never emits the delimiter, every rollout parses to a
# single candidate, and VPO degenerates to scalar GRPO. The warmup data was
# built by gen_sft_data.py (gold-anchored, LLM-diversified, reward-validated)
# and lives as a parquet whose `prompt` already carries the multi-answer
# instruction and whose `completion` is the <NEXT_ANSWER>-joined chain.
# Mirrors the SFT-then-GRPO structure of qwen-maxrl.py.
# ---------------------------------------------------------------------------
RUN_SFT = os.environ.get("RUN_SFT", "1") == "1"
SFT_DATA = os.environ.get(
    "SFT_DATA", "hf://datasets/alphaXiv/vpo-toolrl-sft/train.parquet"
)

if RUN_SFT:
    sft_df = pd.read_parquet(SFT_DATA).copy()

    def _to_text(row):
        # NOTE: do NOT pass the completion through apply_chat_template -- Qwen3's
        # template reformats assistant content around </think> and DROPS
        # everything after the first think+content block, silently truncating the
        # multi-answer chain to a single candidate. Instead render only the prompt
        # (with the generation prompt) and append the completion verbatim + EOS,
        # so the full <NEXT_ANSWER> chain is preserved and matches exactly what RL
        # asks the model to generate after the same prefix.
        prompt_text = tokenizer.apply_chat_template(
            list(row["prompt"]), tokenize=False, add_generation_prompt=True
        )
        return prompt_text + row["completion"] + tokenizer.eos_token

    sft_df["text"] = sft_df.apply(_to_text, axis=1)
    sft_dataset = Dataset.from_pandas(sft_df[["text"]])
    print(f"[VPO] SFT warmup on {len(sft_dataset)} multi-answer examples from {SFT_DATA}")

    sft_trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=sft_dataset,
        args=SFTConfig(
            dataset_text_field="text",
            per_device_train_batch_size=int(os.environ.get("SFT_BATCH", "2")),
            gradient_accumulation_steps=1,
            warmup_steps=5,
            num_train_epochs=float(os.environ.get("SFT_EPOCHS", "1")),
            learning_rate=2e-4,
            logging_steps=5,
            optim="adamw_8bit",
            weight_decay=0.001,
            lr_scheduler_type="linear",
            seed=3407,
            report_to=REPORT_TO,
            output_dir=os.path.join(ARTIFACTS_DIR, "outputs_vpo_sft"),
        ),
    )
    sft_trainer.train()

    del sft_df, sft_dataset, sft_trainer
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Dataset: ToolRL (rlla_4k), vendored as parquet alongside this script.
# Each row's prompt is [system, user]; reward_model.ground_truth is the gold
# <think>/<tool_call>/<response> string. We append a multi-answer instruction
# to the system message so the model emits VPO_M delimiter-separated candidates.
# ---------------------------------------------------------------------------
TOOLRL_DATA = os.environ.get(
    "TOOLRL_DATA", "hf://datasets/alphaXiv/toolrl/train.parquet"
)

MULTI_ANSWER_INSTRUCTION = (
    "\n\n**Produce Multiple Candidate Answers**\n"
    f"Generate {VPO_M} alternative candidate answers to the request, each a "
    "complete and independent attempt that follows the Output Format above "
    f"(its own <think>...</think> and the appropriate <tool_call>/<response>). "
    f"Separate consecutive candidates with a line containing exactly "
    f"`{VPO_DELIM}` and nothing else. Make the candidates genuinely DIFFERENT "
    "from one another (different tool choices, parameter fillings, or "
    "reasoning) rather than restating the same answer."
)


def _build_dataset(path):
    df = pd.read_parquet(path)
    rows = []
    for _, row in df.iterrows():
        prompt_msgs = list(row["prompt"])  # numpy array of dicts -> list
        msgs = []
        for m in prompt_msgs:
            content = m["content"]
            if m["role"] == "system":
                content = content + MULTI_ANSWER_INSTRUCTION
            msgs.append({"role": m["role"], "content": content})
        rows.append({"prompt": msgs, "answer": row["reward_model"]["ground_truth"]})
    return Dataset.from_list(rows)


dataset = _build_dataset(TOOLRL_DATA)
print(f"[VPO] Loaded {len(dataset)} ToolRL examples from {TOOLRL_DATA}")

# Filter by tokenized prompt length (mirror qwen-maxrl's length budgeting).
tokenized = dataset.map(
    lambda x: {"L": len(tokenizer.apply_chat_template(x["prompt"], add_generation_prompt=True, tokenize=True))}
)
maximum_length = int(np.quantile(tokenized["L"], 0.9))
print("Max prompt length (p90) = ", maximum_length)
dataset = dataset.select(np.where(np.array(tokenized["L"]) <= maximum_length)[0])
del tokenized

max_prompt_length = maximum_length + 1
max_completion_length = max_seq_length - max_prompt_length


# ---------------------------------------------------------------------------
# Reward vector machinery (ported from ToolRL rlla.py).
# ---------------------------------------------------------------------------
def _match_score(list1, list2):
    """Frequency-aware Jaccard-like overlap, order-insensitive. In [0, 1]."""
    if list1 == list2:
        return 1.0
    if not list1 or not list2:
        return 0.0
    c1, c2 = Counter(list1), Counter(list2)
    inter = sum(min(c1[k], c2[k]) for k in c1.keys() & c2.keys())
    denom = len(list1) + len(list2) - inter
    return inter / denom if denom > 0 else 0.0


_THINK_RESP = re.compile(r"^<think>.*?</think>\s*<response>.*?</response>\s*$", re.DOTALL)
_THINK_CALL = re.compile(r"^<think>.*?</think>\s*<tool_call>\n.*?\n</tool_call>\s*$", re.DOTALL)
_THINK_BOTH = re.compile(
    r"^<think>.*?</think>\s*<tool_call>\n.*?\n</tool_call>\s*<response>.*?</response>\s*$", re.DOTALL
)
_THINK_ONLY = re.compile(r"^<think>.*?</think>\s*$", re.DOTALL)


def _format_ok(response, ans):
    """Binary structural format match, conditioned on the gold answer's shape."""
    r = response.strip()
    has_resp = "<response>" in ans
    has_call = "<tool_call>" in ans
    if has_resp and not has_call:
        return float(bool(_THINK_RESP.search(r)) and r.count("<response>") == 1)
    if has_call and not has_resp:
        return float(bool(_THINK_CALL.search(r)) and r.count("<tool_call>") == 1)
    if has_call and has_resp:
        return float(
            bool(_THINK_BOTH.search(r))
            and r.count("<tool_call>") == 1
            and r.count("<response>") == 1
        )
    return float(bool(_THINK_ONLY.search(r)))


def _parse_tools(block_owner):
    """Extract the list of {name, parameters} dicts from a <tool_call> block."""
    inner = block_owner.split("<tool_call>")[1].split("</tool_call>")[0].strip()
    return [json.loads(t) for t in inner.split("\n") if t.strip()]


def _tool_components(gt_tools, pd_tools):
    """Return (name_f1, param_name_f1, value_correctness) in [0, 1]."""
    gt_names = [t["name"] for t in gt_tools]
    pd_names = [t["name"] for t in pd_tools]
    name_f1 = _match_score(list(gt_names), list(pd_names))

    # Greedily match each gt tool to its best unused pd tool of the same name,
    # accumulating param-name overlap and exact value matches.
    used = set()
    pname_num = pname_den = 0.0
    val_num = val_den = 0.0
    for gt in gt_tools:
        gname = gt["name"]
        gparams = gt.get("parameters", {}) or {}
        pname_den += 1.0
        val_den += max(len(gparams), 0)
        best_i, best_score, best_pd = -1, -1.0, None
        for i, pt in enumerate(pd_tools):
            if i in used or pt.get("name") != gname:
                continue
            pparams = pt.get("parameters", {}) or {}
            pn = _match_score(list(gparams.keys()), list(pparams.keys()))
            vc = sum(1.0 for k, v in gparams.items() if k in pparams and pparams[k] == v)
            s = pn + vc
            if s > best_score:
                best_i, best_score, best_pd = i, s, pt
        if best_pd is not None:
            used.add(best_i)
            pparams = best_pd.get("parameters", {}) or {}
            pname_num += _match_score(list(gparams.keys()), list(pparams.keys()))
            val_num += sum(1.0 for k, v in gparams.items() if k in pparams and pparams[k] == v)

    param_name_f1 = pname_num / pname_den if pname_den > 0 else 1.0
    value_corr = val_num / val_den if val_den > 0 else 1.0
    return name_f1, param_name_f1, value_corr


def reward_vector(response, ans):
    """4-dim reward in [0, 1]: [format, name_f1, param_name_f1, value_corr]."""
    fmt = _format_ok(response, ans)

    if "<tool_call>" not in ans:
        # No tool call expected: correctness collapses to the format signal
        # (these examples carry little Pareto structure -- expected & fine).
        return np.array([fmt, fmt, fmt, fmt], dtype=np.float32)

    try:
        gt_tools = _parse_tools(ans)
        assert "<tool_call>" in response and "</tool_call>" in response
        pd_tools = _parse_tools(response)
        if gt_tools == pd_tools:
            return np.array([fmt, 1.0, 1.0, 1.0], dtype=np.float32)
        name_f1, pn_f1, val = _tool_components(gt_tools, pd_tools)
        return np.array([fmt, name_f1, pn_f1, val], dtype=np.float32)
    except Exception:
        return np.array([fmt, 0.0, 0.0, 0.0], dtype=np.float32)


def split_candidates(text):
    """Split a multi-answer chain into <= VPO_M candidate strings."""
    parts = [p.strip() for p in text.split(VPO_DELIM)]
    parts = [p for p in parts if p]
    if not parts:
        return [text.strip()]
    return parts[:VPO_M]


# ---------------------------------------------------------------------------
# VPO set-level reward: R(S) = mean_k max_{y in S} w_k . r(x, y), w_k ~ Dir(alpha)
# Returned per completion (== per multi-answer chain == per candidate set).
# ---------------------------------------------------------------------------
PRINTED_TIMES = 0
PRINT_EVERY_STEPS = 5


def vpo_reward(prompts, completions, answer, **kwargs):
    global PRINTED_TIMES
    responses = [c[0]["content"] for c in completions]

    # K scalarization weights, shared across the whole group (the GRPO baseline
    # cancels their common randomness in the advantage).
    weights = np.random.dirichlet(np.full(REWARD_DIM, VPO_ALPHA), size=VPO_K).astype(np.float32)

    scores = []
    pairwise_l1 = []  # reward-space diversity, logged only (NOT optimized)
    n_cands = []      # candidates parsed per rollout (logged only)
    set_minus_best_single = []  # R(S) - best single-candidate scalarized reward
    for resp, ans in zip(responses, answer):
        cands = split_candidates(resp)
        n_cands.append(len(cands))
        vecs = np.stack([reward_vector(c, ans) for c in cands], axis=0)  # (|S|, d)

        # max over the set under each sampled scalarization, then average over k.
        scalarized = vecs @ weights.T          # (|S|, K)
        set_reward = scalarized.max(axis=0).mean()
        scores.append(float(set_reward))

        # How much the SET beats its single best member. If this is ~0, a lone
        # candidate already maxes the reward -> no incentive to keep >1.
        best_single = scalarized.mean(axis=1).max()  # per-candidate mean-over-k, best
        set_minus_best_single.append(float(set_reward - best_single))

        if len(vecs) > 1:
            d = 0.0
            n = 0
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    d += float(np.abs(vecs[i] - vecs[j]).sum())
                    n += 1
            pairwise_l1.append(d / n)
        else:
            pairwise_l1.append(0.0)

    if PRINTED_TIMES % PRINT_EVERY_STEPS == 0:
        ex_cands = split_candidates(responses[0])
        print("*" * 20 + " VPO sample " + "*" * 20)
        print(f"# candidates parsed (first rollout): {len(ex_cands)}")
        print(f"# candidates parsed (batch mean / max): {np.mean(n_cands):.2f} / {int(np.max(n_cands))}")
        print(f"mean R(S) - best single candidate this batch: {np.mean(set_minus_best_single):.4f}")
        print(f"reward vectors: {[reward_vector(c, answer[0]).tolist() for c in ex_cands]}")
        print(f"set reward: {scores[0]:.4f}")
        print(f"mean reward-space diversity (pairwise L1) this batch: {np.mean(pairwise_l1):.4f}")
        print(f"first candidate:\n{ex_cands[0][:800]}")
    PRINTED_TIMES += 1

    return scores


vllm_sampling_params = SamplingParams(
    min_p=0.1,
    top_p=1.0,
    top_k=-1,
    seed=3407,
    stop=[tokenizer.eos_token],
    include_stop_str_in_output=True,
)

training_args = GRPOConfig(
    vllm_sampling_params=vllm_sampling_params,
    temperature=1.0,
    learning_rate=5e-6,
    weight_decay=0.001,
    warmup_steps=20,
    lr_scheduler_type="linear",
    optim="adamw_8bit",
    logging_steps=1,
    per_device_train_batch_size=int(os.environ.get("VPO_BATCH", "16")),
    gradient_accumulation_steps=1,
    num_generations=int(os.environ.get("VPO_NUM_GEN", "16")),
    max_prompt_length=max_prompt_length,
    max_completion_length=max_completion_length,
    max_steps=int(os.environ.get("MAX_STEPS", "1000")),
    save_steps=100,
    report_to=REPORT_TO,
    output_dir=OUTPUT_DIR,
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[vpo_reward],
    args=training_args,
    train_dataset=dataset,
)
trainer.train()

model.save_lora(LORA_DIR)

with safe_open(os.path.join(LORA_DIR, "adapter_model.safetensors"), framework="pt") as f:
    for key in f.keys():
        tensor = f.get_tensor(key)
        n_zeros = (tensor == 0).sum() / tensor.numel()
        assert n_zeros.item() != tensor.numel()

# Quick sanity generation.
sample = dataset[0]
text = tokenizer.apply_chat_template(sample["prompt"], add_generation_prompt=True, tokenize=False)
sampling_params = SamplingParams(temperature=1.0, top_k=50, max_tokens=max_completion_length)
output = model.fast_generate(
    text,
    sampling_params=sampling_params,
    lora_request=model.load_lora(LORA_DIR),
)[0].outputs[0].text
print("=" * 20 + " sample multi-answer chain " + "=" * 20)
print(output)


# ---------------------------------------------------------------------------
# best@k evaluation on the held-out ToolRL test split.
#
# Test-time search metric (the paper's headline): for a pool of k sampled
# candidates, take the best one under the fixed DEPLOYMENT weighting w*, and
# report the expected value as k grows. A VPO policy that keeps diverse,
# specialized candidates should let best@k keep climbing with k; a mode-collapsed
# policy plateaus because extra samples are near-duplicates.
#
# Pool construction: EVAL_ROLLOUTS multi-answer chains per prompt, each split
# into <= VPO_M candidates -> a pool of ~EVAL_ROLLOUTS*VPO_M candidates. Each is
# scored with reward_vector and scalarized by w* (uniform: equal weight on the
# 4 reward dims == mean reward). best@k uses the exact expected-max-of-a-random
# k-subset estimator, averaged over the test prompts that have >= k candidates.
# ---------------------------------------------------------------------------
RUN_EVAL = os.environ.get("RUN_EVAL", "1") == "1"

if RUN_EVAL:
    import math
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    TOOLRL_TEST = os.environ.get("TOOLRL_TEST", "hf://datasets/alphaXiv/toolrl/test.parquet")
    EVAL_ROLLOUTS = int(os.environ.get("EVAL_ROLLOUTS", "8"))
    K_MAX = int(os.environ.get("EVAL_K_MAX", "16"))
    W_STAR = np.full(REWARD_DIM, 1.0 / REWARD_DIM, dtype=np.float32)  # deployment scalar

    test_dataset = _build_dataset(TOOLRL_TEST)
    print(f"[VPO] best@k eval on {len(test_dataset)} test prompts "
          f"({EVAL_ROLLOUTS} rollouts each, w*={W_STAR.tolist()})")

    eval_lora = model.load_lora(LORA_DIR)
    eval_sampling = SamplingParams(
        temperature=1.0, top_k=50, n=EVAL_ROLLOUTS,
        max_tokens=max_completion_length,
    )
    prompt_texts = [
        tokenizer.apply_chat_template(ex["prompt"], add_generation_prompt=True, tokenize=False)
        for ex in test_dataset
    ]
    gen = model.fast_generate(prompt_texts, sampling_params=eval_sampling, lora_request=eval_lora)

    def expected_best_at_k(scalars_desc_sorted_asc, k):
        """E[max of a uniformly-random size-k subset], exact. Input sorted asc."""
        n = len(scalars_desc_sorted_asc)
        denom = math.comb(n, k)
        return sum(scalars_desc_sorted_asc[i] * math.comb(i, k - 1) for i in range(n)) / denom

    # Per-prompt scalarized candidate pools.
    pools = []
    for ex, out in zip(test_dataset, gen):
        ans = ex["answer"]
        scalars = []
        for o in out.outputs:
            for cand in split_candidates(o.text):
                scalars.append(float(reward_vector(cand, ans) @ W_STAR))
        if scalars:
            pools.append(sorted(scalars))

    # best@k averaged over prompts with at least k candidates.
    ks, curve = [], []
    for k in range(1, K_MAX + 1):
        vals = [expected_best_at_k(p, k) for p in pools if len(p) >= k]
        if not vals:
            break
        ks.append(k)
        curve.append(float(np.mean(vals)))

    table = {"k": ks, "best_at_k": curve,
             "w_star": W_STAR.tolist(), "rollouts": EVAL_ROLLOUTS,
             "n_prompts": len(pools)}
    json_path = os.path.join(ARTIFACTS_DIR, "vpo_best_at_k.json")
    png_path = os.path.join(ARTIFACTS_DIR, "vpo_best_at_k.png")
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(table, f, indent=2)

    plt.figure(figsize=(6, 4))
    plt.plot(ks, curve, marker="o")
    plt.xlabel("k (candidate pool size)")
    plt.ylabel("best@k  (scalarized reward under w*)")
    plt.title("VPO best@k on ToolRL test")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)

    print("=" * 20 + " VPO best@k (ToolRL test) " + "=" * 20)
    for k, v in zip(ks, curve):
        print(f"  best@{k:<2d} = {v:.4f}")
    print(f"[VPO] saved curve -> {png_path}")
    print(f"[VPO] saved values -> {json_path}")
