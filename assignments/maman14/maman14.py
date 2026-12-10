from turtledemo.clock import current_day

import torch
from torch.fx.traceback import current_meta
from transformers import pipeline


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
from datasets import get_dataset_config_names
from datasets import load_dataset

max_new_tokens = 120
n_articles = 3

prompt = "Summarize the following text in 2 concise sentences:\n\n"

def summarize_with_model(checkpoint: str, prompt: str, max_new_tokens: int, articles: list[str]) -> list[str]:
    generator = pipeline(
        task="text-generation",
        model=checkpoint,
        dtype=dtype,
        device=device,
    )

    result = []
    for article in articles:
        messages = [
            {
                "role": "user",
                # "content": f"Summarize the following text in 2 concise sentences:\n\n{articles}",
                "content": f"{prompt}{article}",
            }
        ]

        outputs = generator(
            messages,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_full_text=False,
        )

        result.append(outputs[0]["generated_text"])

    # Clean up memory between models on unified-memory machines
    del generator
    if device == "mps":
        torch.mps.empty_cache()

    return result

configs = get_dataset_config_names("abisee/cnn_dailymail")
print(configs)

dataset = load_dataset("abisee/cnn_dailymail", '3.0.0', split="test")
articles = dataset[:n_articles]["article"]
highlights = dataset[:n_articles]["highlights"]
result = {}
for model in MODELS:
    summaries = summarize_with_model(model, prompt, 120, articles)
    result[model] = summaries

# B.2

for idx, (article, ref_summary) in enumerate(zip(articles, highlights), start=1):
    print("=" * 80)
    print(f"Article {idx}")
    print("-" * 80)
    print(f"[Reference Summary]\n{ref_summary}\n")

    for model_name, summaries in result.items():
        print(f"[{model_name}]\n{summaries[idx - 1]}\n")


# B.3
from rouge_score import rouge_scorer
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

scores = {}
for model in result.keys():
    pred_list = result[model]
    current_model_scores = []
    for ref, pred in zip(highlights, pred_list):
        current_model_scores.append(scorer.score(ref, pred))
    scores[model] = current_model_scores

pass