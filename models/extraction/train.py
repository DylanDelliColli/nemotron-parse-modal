"""LoRA fine-tuning for Qwen2.5-7B-Instruct on Modal.

Trains a LoRA adapter for invoice field extraction using SFT.
Training data stays on Modal infrastructure (never downloaded externally).

Upload data:  modal run models/extraction/train.py::upload --data-path training_data/combined.jsonl
Train:        modal run models/extraction/train.py::run_training
List:         modal run models/extraction/train.py::list_adapters
"""

from pathlib import Path

import modal

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
MINUTES = 60

# --- Container image (training dependencies) ---
train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.46.0",
        "peft>=0.13.0",
        "trl>=0.12.0",
        "datasets",
        "accelerate",
        "bitsandbytes",
        "hf_transfer",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

# --- Volumes ---
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
adapter_vol = modal.Volume.from_name("lora-adapters", create_if_missing=True)
training_data_vol = modal.Volume.from_name("training-data", create_if_missing=True)

app = modal.App("extraction-training")


@app.function(
    image=train_image,
    volumes={"/training-data": training_data_vol},
    timeout=5 * MINUTES,
)
def upload_training_data(data: bytes, filename: str = "combined.jsonl"):
    """Upload training data JSONL to the Modal volume."""
    dest = Path(f"/training-data/{filename}")
    dest.write_bytes(data)
    training_data_vol.commit()
    print(f"Uploaded {len(data)} bytes → {dest}")


@app.function(
    image=train_image,
    gpu="A10G",
    timeout=60 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache,
        "/adapters": adapter_vol,
        "/training-data": training_data_vol,
    },
)
def train(
    adapter_name: str = "invoice-extraction-v1",
    data_file: str = "combined.jsonl",
    num_epochs: int = 3,
    learning_rate: float = 2e-4,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 4,
    max_length: int = 4096,
):
    """Run LoRA SFT training on the uploaded data."""
    from datasets import load_dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    data_path = f"/training-data/{data_file}"
    if not Path(data_path).exists():
        raise FileNotFoundError(
            f"{data_path} not found. Upload data first: "
            "modal run models/extraction/train.py::upload"
        )

    output_dir = f"/adapters/{adapter_name}"

    # Load training data
    print(f"Loading training data from {data_path} ...")
    dataset = load_dataset("json", data_files=data_path, split="train")
    print(f"Loaded {len(dataset)} examples")

    # LoRA config — target all linear layers for maximum adaptation
    peft_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    # Training config
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=True,
        logging_steps=1,
        save_strategy="epoch",
        save_total_limit=1,
        max_length=max_length,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    print(f"Training {MODEL_NAME} with LoRA (rank={lora_rank}) ...")
    print(f"  Epochs: {num_epochs}")
    print(f"  Effective batch size: {batch_size * gradient_accumulation_steps}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Max length: {max_length}")
    print(f"  Output: {output_dir}")

    trainer = SFTTrainer(
        model=MODEL_NAME,
        train_dataset=dataset,
        args=training_args,
        peft_config=peft_config,
    )

    trainer.train()

    # Save the adapter
    print(f"Saving adapter to {output_dir} ...")
    trainer.save_model(output_dir)
    adapter_vol.commit()

    # Verify saved files
    saved_files = list(Path(output_dir).glob("*"))
    print(f"Saved files: {[f.name for f in saved_files]}")
    print(f"Training complete: {adapter_name}")


@app.function(
    image=train_image,
    volumes={"/adapters": adapter_vol},
    timeout=5 * MINUTES,
)
def list_saved_adapters():
    """List all saved adapters on the volume."""
    adapters_root = Path("/adapters")
    if not adapters_root.exists():
        print("No adapters directory found.")
        return

    for d in sorted(adapters_root.iterdir()):
        if d.is_dir() and (d / "adapter_config.json").exists():
            import json
            config = json.loads((d / "adapter_config.json").read_text())
            rank = config.get("r", "?")
            alpha = config.get("lora_alpha", "?")
            modules = config.get("target_modules", [])
            print(f"  {d.name}  (rank={rank}, alpha={alpha}, modules={len(modules)})")


# --- Local entrypoints (run from your machine) ---

@app.local_entrypoint()
def upload(data_path: str = "training_data/combined.jsonl"):
    """Upload local training data to Modal volume."""
    p = Path(data_path)
    if not p.exists():
        print(f"Error: {p} not found")
        raise SystemExit(1)
    data = p.read_bytes()
    upload_training_data.remote(data, p.name)
    print(f"Uploaded {p} ({len(data)} bytes)")


@app.local_entrypoint()
def run_training(
    adapter_name: str = "invoice-extraction-v1",
    data_file: str = "combined.jsonl",
    epochs: int = 3,
    lr: float = 2e-4,
    rank: int = 16,
    alpha: int = 32,
    batch_size: int = 1,
    grad_accum: int = 4,
    max_length: int = 4096,
):
    """Kick off LoRA training on Modal."""
    train.remote(
        adapter_name=adapter_name,
        data_file=data_file,
        num_epochs=epochs,
        learning_rate=lr,
        lora_rank=rank,
        lora_alpha=alpha,
        batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        max_length=max_length,
    )


@app.local_entrypoint()
def list_adapters():
    """List saved adapters on the Modal volume."""
    list_saved_adapters.remote()
