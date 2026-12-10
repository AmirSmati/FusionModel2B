
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_DIR = "./liquid-fusion"

print("Loading processor...")

processor = AutoProcessor.from_pretrained(
    MODEL_DIR,
    trust_remote_code=True,
    local_files_only=True
)

print("Loading BF16 model...")

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_DIR,
    dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True,
    use_kernels=False
)

print("\nModel loaded successfully!")
print("Model dtype:", next(model.parameters()).dtype)


print(
    "GPU memory allocated:",
    round(torch.cuda.memory_allocated() / 1024**3, 2),
    "GB"
)

print(
    "GPU memory reserved:",
    round(torch.cuda.memory_reserved() / 1024**3, 2),
    "GB"
)
