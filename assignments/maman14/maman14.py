import time
from statistics import fmean

import torch
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import pipeline
from datasets import get_dataset_config_names
from datasets import load_dataset

# ==============================================================================
# Configuration
# ==============================================================================
# Select Apple Silicon MPS if available, otherwise CUDA or CPU
if torch.backends.mps.is_available():
    device = "mps"
    dtype = torch.float16
elif torch.cuda.is_available():
    device = "cuda"
    dtype = torch.bfloat16
else:
    device = "cpu"
    dtype = torch.float32


# ==============================================================================
# Section A
# ==============================================================================

MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",        # Qwen family (~1.54B params)
    "unsloth/Llama-3.2-1B-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct", # SmolLM2 family (~362M params, faster download than 1.7B)
]


# ==============================================================================
# Section B
# ==============================================================================
# B.1

max_new_tokens = 120
n_articles = 3

prompt_1 = "Create a short factual summary of the following article:\n"

def summarize_with_model(
    checkpoint: str,
    prompt: str,
    max_new_tokens: int,
    articles: list[str],
    use_chat_template: bool = True,
    prompt_suffix: str = "",
    demos: list[tuple[str, str]] | None = None,
) -> tuple[list[str], float]:
    generator = pipeline(
        task="text-generation",
        model=checkpoint,
        dtype=dtype,
        device=device,
    )
    max_context_tokens = (
        getattr(generator.model.config, "max_position_embeddings", None)
        if demos
        else None
    )

    result: list[str] = []
    total_start: float = time.perf_counter()

    for article in articles:
        if demos:
            formatted_prompt = build_few_shot_prompt(prompt, demos, article)
            if max_context_tokens is not None:
                input_tokens = len(
                    generator.tokenizer.encode(formatted_prompt, add_special_tokens=True)
                )
                if input_tokens + max_new_tokens > max_context_tokens:
                    raise ValueError(
                        f"Prompt ({input_tokens} tokens) + max_new_tokens ({max_new_tokens}) "
                        f"exceeds {checkpoint} context window ({max_context_tokens})."
                    )
            model_input = formatted_prompt
        else:
            content = f"{prompt}{article}{prompt_suffix}"
            model_input = [{"role": "user", "content": content}] if use_chat_template else content

        outputs = generator(
            model_input,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_full_text=False,
        )

        generated = outputs[0]["generated_text"]
        result.append(generated.strip())

    total_seconds = time.perf_counter() - total_start

    # Clean up memory between models on unified-memory machines
    del generator
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()

    return result, total_seconds
configs = get_dataset_config_names("abisee/cnn_dailymail")
print(configs)

dataset = load_dataset("abisee/cnn_dailymail", '3.0.0', split="test")
articles = dataset[:n_articles]["article"]
highlights = dataset[:n_articles]["highlights"]
results = {}
for model in MODELS:
    model_results, duration = summarize_with_model(model, prompt_1, max_new_tokens, articles)
    results[model] = {"summaries": model_results, "duration": duration}

# B.2
for idx, (article, ref_summary) in enumerate(zip(articles, highlights)):
    print("=" * 80)
    print(f"Article {idx}")
    print("-" * 80)
    print(f"[Reference Summary]\n{ref_summary}\n")

    for model_name, model_results in results.items():
        print(f"[{model_name}]\n{model_results["summaries"][idx]}\n")

# B.3
METRICS = ["rouge1", "rouge2", "rougeL"]
scorer = rouge_scorer.RougeScorer(METRICS, use_stemmer=True)

scores: dict[str, list[dict[str, rouge_scorer.scoring.Score]]] = {}

for model, result in results.items():
    model_scores = []
    for ref, pred in zip(highlights, result["summaries"]):
        model_scores.append(scorer.score(ref, pred))
    scores[model] = model_scores

# B.4
rows = []
for model, model_scores in scores.items():
    rouge1_avg = fmean(item["rouge1"].fmeasure for item in model_scores)
    rouge2_avg = fmean(item["rouge2"].fmeasure for item in model_scores)
    rougeL_avg = fmean(item["rougeL"].fmeasure for item in model_scores)
    avg_inference_sec = results[model]["duration"] / len(articles)

    rows.append((
        model,
        f"{rouge1_avg:.4f}",
        f"{rouge2_avg:.4f}",
        f"{rougeL_avg:.4f}",
        f"{avg_inference_sec:.4f}s",
    ))

headers = ("Model", "ROUGE-1 Avg", "ROUGE-2 Avg", "ROUGE-L Avg", "Avg Inference Time")
col_widths = [
    max(len(headers[i]), max(len(row[i]) for row in rows))
    for i in range(len(headers))
]

def format_row(values: tuple[str, ...]) -> str:
    return " | ".join(val.ljust(col_widths[i]) for i, val in enumerate(values))

separator = "-+-".join("-" * width for width in col_widths)

print(format_row(headers))
print(separator)
for row in rows:
    print(format_row(row))

# TODO: analysis

# ==============================================================================
# Section C
# ==============================================================================
# C.1

selected_model = MODELS[0]
prompts = [
    prompt_1,  # e.g., "Create a short factual summary of the following article:\n"
    "Extract the 3 key highlights from this news report, matching CNN/DailyMail highlight style:\n",
    "In one single, objective sentence (under 30 words), state the core news event described in the text below:\n",
]
# C.2
results = {}
for prompt in prompts:
    model_results, duration = summarize_with_model(selected_model, prompt, max_new_tokens, articles)
    results[prompt] = {"summaries": model_results, "duration": duration}

for idx, (article, ref_summary) in enumerate(zip(articles, highlights)):
    print("=" * 80)
    print(f"Article {idx}")
    print("-" * 80)
    print(f"[Reference Summary]\n{ref_summary}\n")

    for prompt, model_results in results.items():
        print(f"[{prompt}]\n{model_results["summaries"][idx]}\n")

# C.3

scores = {}

for prompt, result in results.items():
    prompt_scores = []
    for ref, pred in zip(highlights, result["summaries"]):
        prompt_scores.append(scorer.score(ref, pred))
    scores[prompt] = prompt_scores

rows = []
for prompt, prompt_scores in scores.items():
    rouge1_avg = fmean(item["rouge1"].fmeasure for item in prompt_scores)
    rouge2_avg = fmean(item["rouge2"].fmeasure for item in prompt_scores)
    rougeL_avg = fmean(item["rougeL"].fmeasure for item in prompt_scores)
    avg_inference_sec = results[prompt]["duration"] / len(articles)

    rows.append((
        prompt,
        f"{rouge1_avg:.4f}",
        f"{rouge2_avg:.4f}",
        f"{rougeL_avg:.4f}",
        f"{avg_inference_sec:.4f}s",
    ))

headers = ("Prompt", "ROUGE-1 Avg", "ROUGE-2 Avg", "ROUGE-L Avg", "Avg Inference Time")
col_widths = [
    max(len(headers[i]), max(len(row[i]) for row in rows))
    for i in range(len(headers))
]

def format_row(values: tuple[str, ...]) -> str:
    return " | ".join(val.ljust(col_widths[i]) for i, val in enumerate(values))

separator = "-+-".join("-" * width for width in col_widths)

print(format_row(headers))
print(separator)
for row in rows:
    print(format_row(row))

# C.4
# TODO

# ==============================================================================
# Section D
# ==============================================================================

target_model = selected_model
target_prompt = prompt_1
sample_idx = 0
sample_article = articles[sample_idx]

tokenizer = AutoTokenizer.from_pretrained(target_model)
model = AutoModelForCausalLM.from_pretrained(target_model, dtype=dtype).to(device)
model.eval()

# Ensure pad_token_id is set cleanly for generation
if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

messages = [
    {
        "role": "user",
        "content": f"{target_prompt}{sample_article}",
    }
]

formatted_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = tokenizer(formatted_text, return_tensors="pt").to(device)
input_len = inputs["input_ids"].shape[1]

start_time = time.perf_counter()
with torch.inference_mode():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
direct_elapsed = time.perf_counter() - start_time

generated_ids = output_ids[0][input_len:]
direct_summary = tokenizer.decode(generated_ids, skip_special_tokens=True)

# Clean up direct model before running pipeline comparison
del model
if device == "mps":
    torch.mps.empty_cache()
elif device == "cuda":
    torch.cuda.empty_cache()

pipe_summaries, pipe_elapsed = summarize_with_model(
    checkpoint=target_model,
    prompt=target_prompt,
    max_new_tokens=max_new_tokens,
    articles=[sample_article],
)
pipeline_summary = pipe_summaries[0]

print("=" * 80)
print(f"Model: {target_model} | Article index: {sample_idx}")
print("-" * 80)
print(f"[Reference Summary]\n{highlights[sample_idx]}\n")
print(f"[AutoModel + Tokenizer generate() | {direct_elapsed:.4f}s]\n{direct_summary}\n")
print(f"[pipeline() | {pipe_elapsed:.4f}s]\n{pipeline_summary}\n")
print(f"Exact match: {direct_summary == pipeline_summary}")


# ==============================================================================
# Section E
# ==============================================================================
# E.1
BASE_MODEL = "Qwen/Qwen2.5-1.5B"
zero_shot_prompt = "Summarize the following text:\n"

zero_shot_summaries, zero_shot_duration = summarize_with_model(
    checkpoint=BASE_MODEL,
    prompt=zero_shot_prompt,
    max_new_tokens=max_new_tokens,
    articles=articles,
    use_chat_template=False,
    prompt_suffix="\n\nSummary:",
)

for idx, (ref_summary, pred_summary) in enumerate(zip(highlights, zero_shot_summaries)):
    print("=" * 80)
    print(f"Article {idx}")
    print("-" * 80)
    print(f"[Reference Summary]\n{ref_summary}\n")
    print(f"[{BASE_MODEL} - Zero-Shot]\n{pred_summary}\n")


# E.2
SHOT_COUNTS = [1, 3, 5]
max_shots = max(SHOT_COUNTS)

train_dataset = load_dataset("abisee/cnn_dailymail", "3.0.0", split="train")
demonstrations = [
    (item["article"], item["highlights"])
    for item in train_dataset.select(range(max_shots))
]


def build_few_shot_prompt(
    instruction: str,
    demos: list[tuple[str, str]],
    target_article: str,
) -> str:
    parts = [instruction.rstrip()]
    for demo_article, demo_summary in demos:
        parts.append(f"Article:\n{demo_article.strip()}\n\nSummary:\n{demo_summary.strip()}")
    parts.append(f"Article:\n{target_article.strip()}\n\nSummary:")
    return "\n\n---\n\n".join(parts)


few_shot_results: dict[int, dict[str, object]] = {}
for k in SHOT_COUNTS:
    k_demos = demonstrations[:k]
    k_summaries, k_duration = summarize_with_model(
        checkpoint=BASE_MODEL,
        prompt=zero_shot_prompt,
        max_new_tokens=max_new_tokens,
        articles=articles,
        use_chat_template=False,
        demos=k_demos,
    )
    few_shot_results[k] = {
        "summaries": k_summaries,
        "duration": k_duration,
    }

for idx, ref_summary in enumerate(highlights):
     print("=" * 80)
     print(f"Article {idx}")
     print("-" * 80)
     print(f"[Reference Summary]\n{ref_summary}\n")
     for k in SHOT_COUNTS:
         pred_summary = few_shot_results[k]["summaries"][idx]
         print(f"[{BASE_MODEL} - {k}-Shot]\n{pred_summary}\n")

# E.3
METRICS = ["rouge1", "rouge2", "rougeL"]
scorer = rouge_scorer.RougeScorer(METRICS, use_stemmer=True)

section_e_results = {
    "Zero-Shot": {
        "summaries": zero_shot_summaries,
        "duration": zero_shot_duration,
    },
    **{
        f"{k}-Shot": few_shot_results[k]
        for k in SHOT_COUNTS
    },
}

e_scores: dict[str, list[dict[str, rouge_scorer.scoring.Score]]] = {}
for config_name, res in section_e_results.items():
    e_scores[config_name] = [
        scorer.score(ref, pred)
        for ref, pred in zip(highlights, res["summaries"])
    ]

rows = []
for config_name, config_scores in e_scores.items():
    rouge1_avg = fmean(item["rouge1"].fmeasure for item in config_scores)
    rouge2_avg = fmean(item["rouge2"].fmeasure for item in config_scores)
    rougeL_avg = fmean(item["rougeL"].fmeasure for item in config_scores)
    avg_inference_sec = section_e_results[config_name]["duration"] / len(articles)

    rows.append((
        config_name,
        f"{rouge1_avg:.4f}",
        f"{rouge2_avg:.4f}",
        f"{rougeL_avg:.4f}",
        f"{avg_inference_sec:.4f}s",
    ))

headers = ("Configuration", "ROUGE-1 Avg", "ROUGE-2 Avg", "ROUGE-L Avg", "Avg Inference Time")
col_widths = [
    max(len(headers[i]), max(len(row[i]) for row in rows))
    for i in range(len(headers))
]

def format_e_row(values: tuple[str, ...]) -> str:
    return " | ".join(val.ljust(col_widths[i]) for i, val in enumerate(values))

separator = "-+-".join("-" * width for width in col_widths)

print(format_e_row(headers))
print(separator)
for row in rows:
    print(format_e_row(row))