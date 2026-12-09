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

sample_article = (
    "Researchers at the University of Cambridge have developed a new low-cost "
    "catalyst that converts carbon dioxide and plastic waste into sustainable "
    "fuels using only solar energy. Unlike traditional recycling methods that "
    "require high temperatures and fossil-fuel-powered reactors, the solar-driven "
    "system operates at room temperature and pressure. In laboratory tests, the "
    "integrated reactor simultaneously transformed PET plastic bottles into "
    "glycolic acid—a chemical widely used in cosmetics—while reducing greenhouse "
    "gas emissions into synthesis gas. The team plans to scale the prototype "
    "over the next five years for industrial wastewater and municipal recycling plants."
)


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
        max_new_tokens=120,
        do_sample=False,
        return_full_text=False,
    )

    # Clean up memory between models on unified-memory machines
    del generator
    if device == "mps":
        torch.mps.empty_cache()

    return outputs[0]["generated_text"].strip()


if __name__ == "__main__":
    for model_id in MODELS:
        print(f"=== {model_id} ===")
        summary = summarize_with_model(model_id, sample_article)
        print(summary)
        print()