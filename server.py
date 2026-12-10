
import io
import threading
from contextlib import asynccontextmanager

import torch
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from transformers import (TextIteratorStreamer, AutoModelForImageTextToText, AutoProcessor)
from fastapi.responses import StreamingResponse

MODEL_DIR = "./liquid-fusion"

processor = None
model = None
generation_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global processor, model

    print("Loading Liquid Fusion processor...")

    processor = AutoProcessor.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
        local_files_only=True
    )

    print("Loading Liquid Fusion BF16 model...")

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
        use_kernels=False
    )

    model.eval()

    print("Model loaded successfully!")

    yield

    print("Shutting down model server...")
    del model
    del processor


app = FastAPI(
    title="Liquid Fusion VL API",
    description="Local text and vision inference API",
    version="1.0.0",
    lifespan=lifespan
)


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = Field(default=2048, ge=1, le=2048)

def ModelExist(model = None):
    if model is None : 
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    
def run_inference(messages, max_new_tokens):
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

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
            use_cache=True
        )

    generated = output_ids[:, inputs["input_ids"].shape[1]:]

    response = processor.batch_decode(
        generated,
        skip_special_tokens=True
    )[0]

    print("\n--- RAW MODEL OUTPUT ---")
    print(repr(response))
    print("--- END RAW OUTPUT ---\n")

    if "</think>" in response:
        response = response.split("</think>", 1)[1]

    return response.strip()


@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None else "loading",
        "model": "Liquid-Fusion-VL-2B",
        "dtype": "bfloat16",
        "device": str(model.device) if model is not None else None,
        "gpu_available": torch.cuda.is_available(),
        "gpu_memory_allocated_gb": (
            round(torch.cuda.memory_allocated() / 1024**3, 2)
            if torch.cuda.is_available() else None
        )
    }


@app.post("/generate")
async def generate(request: GenerateRequest):
    ModelExist(model)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": request.prompt}
            ]
        }
    ]

    try:
        with generation_lock:
            response = await run_in_threadpool(
                run_inference,
                messages,
                request.max_new_tokens
            )

        return {"response": response}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/vision")
async def vision(
    prompt: str = Form("Describe this image."),
    max_new_tokens: int = Form(512),
    file: UploadFile = File(...)
):
    ModelExist(model)

    if not 1 <= max_new_tokens <= 1024:
        raise HTTPException(
            status_code=400,
            detail="max_new_tokens must be between 1 and 1024"
        )

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }
    ]

    try:
        with generation_lock:
            response = await run_in_threadpool(
                run_inference,
                messages,
                max_new_tokens
            )

        return {"response": response}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/generate/stream")
async def generate_stream(request: GenerateRequest):
    # model exist?
    ModelExist(model)
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": request.prompt}
        ]
    }]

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

    streamer = TextIteratorStreamer(
        processor.tokenizer,
        skip_prompt=True,
        skip_special_tokens=True
    )

    generation_kwargs = {
        **inputs,
        "max_new_tokens": request.max_new_tokens,
        "do_sample": False,
        "repetition_penalty": 1.05,
        "use_cache": True,
        "streamer": streamer
    }

    def generate():
        with torch.inference_mode():
            model.generate(**generation_kwargs)

    def stream():
        with generation_lock:
            thread = threading.Thread(target=generate)
            thread.start()

            for text_chunk in streamer:
                yield text_chunk

            thread.join()

    return StreamingResponse(
        stream(),
        media_type="text/plain"
    )