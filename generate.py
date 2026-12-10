
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_DIR = "./liquid-fusion"

print("Loading processor...")
processor = AutoProcessor.from_pretrained(
    MODEL_DIR,
    trust_remote_code=True,
    local_files_only=True
)

print("Loading model...")
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_DIR,
    dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True,
    use_kernels=False
)

model.eval()

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "What is 2 + 2? Reply with only the number."
            }
        ]
    }
]

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
).to(model.device)

print("Generating response...")

with torch.inference_mode():
    output_ids = model.generate(
        **inputs,
        do_sample=True,
        temperature=0.1,
        top_k=50,
        repetition_penalty=1.1,
        use_cache=True,
        max_new_tokens=256
    )

response = output_ids[:, inputs["input_ids"].shape[1]:]

decoded = processor.batch_decode(
    response,
    skip_special_tokens=True
)[0]

if "</think>" in decoded:
    decoded = decoded.split("</think>", 1)[1]

print("Response:")
print(decoded.strip())
