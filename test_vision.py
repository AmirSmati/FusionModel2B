
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_DIR = "./liquid-fusion"
IMAGE_PATH = "./test_images/sample.jpg"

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

image = Image.open(IMAGE_PATH).convert("RGB")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Describe this image in detail."}
        ]
    }
]

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
)

inputs = {
    key: value.to(model.device) if isinstance(value, torch.Tensor) else value
    for key, value in inputs.items()
}

print("Generating response...")

with torch.inference_mode():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=True,
        temperature=0.1,
        top_k=50,
        repetition_penalty=1.1,
        use_cache=True
    )

response = output_ids[:, inputs["input_ids"].shape[1]:]

decoded = processor.batch_decode(
    response,
    skip_special_tokens=True
)[0]

if "</think>" in decoded:
    decoded = decoded.split("</think>", 1)[1]

print("\nImage description:")
print(decoded.strip())
