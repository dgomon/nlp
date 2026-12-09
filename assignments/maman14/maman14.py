import torch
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
from datasets import get_dataset_config_names
from datasets import load_dataset

max_new_tokens = 120

def summarize_with_model(checkpoint: str, text: str) -> str:
    generator = pipeline(
        task="text-generation",
        model=checkpoint,
        dtype=dtype,
        device=device,
    )

    messages = [
        {
            "role": "user",
            "content": f"Summarize the following text in 2 concise sentences:\n\n{text}",
        }
    ]

    outputs = generator(
        messages,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_full_text=False,
    )

    # Clean up memory between models on unified-memory machines
    del generator
    if device == "mps":
        torch.mps.empty_cache()

    return outputs[0]["generated_text"].strip()

configs = get_dataset_config_names("abisee/cnn_dailymail")
print(configs)

dataset = load_dataset("abisee/cnn_dailymail", '3.0.0', split="train")
for idx in range(10):
    article = dataset[idx]["article"]
    for model in MODELS:
        summary = summarize_with_model(model, article)
        print(summary)

pass


# if __name__ == "__main__":
#     for model_id in MODELS:
#         print(f"=== {model_id} ===")
#         summary = summarize_with_model(model_id, sample_article)
#         print(summary)
#         print()