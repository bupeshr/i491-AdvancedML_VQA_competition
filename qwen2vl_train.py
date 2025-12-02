import torch
import os
import ast
import random
from datasets import load_dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training, PeftModel
from PIL import Image

# please change the config based on your requirement
MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
OUTPUT_DIR = "./qwen2-vl_3epoch_final"
MERGED_MODEL_DIR = os.path.join(OUTPUT_DIR, "final_merged_model")
DATA_ROOT = "./custom_dataset"
TRAIN_IMG_DIR = os.path.join(DATA_ROOT, "train")
CSV_PATH = os.path.join(DATA_ROOT, "train_labels.csv")


processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=256*256, max_pixels=512*512)

def setup_model_for_training():
    print("Setting up Model for Training (4-bit LoRA)")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        use_cache=False
    )
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=16,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "down_proj", "up_proj"],
        task_type=TaskType.CAUSAL_LM,
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model

def load_and_format_data(batch):

    processed_inputs = []
    
    for i in range(len(batch['file'])):
        img_filename = batch['file'][i]
        question = batch['question'][i]
        answer = batch['answer'][i]
        explanation_raw = batch['explanation'][i]

        img_path = os.path.join(TRAIN_IMG_DIR, img_filename)

        image = Image.open(img_path).convert("RGB")

        try:
            expl_list = ast.literal_eval(explanation_raw) if isinstance(explanation_raw, str) else explanation_raw
            if isinstance(expl_list, list) and len(expl_list) > 0:
                explanation = random.choice(expl_list)
            else:
                explanation = str(explanation_raw)
        except:
            explanation = str(explanation_raw)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": f"{question}\nProvide the answer and a short explanation."},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": f"Answer: {answer}\nExplanation: {explanation}"}],
            }
        ]
        
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        
        inputs = processor(
            text=[text],
            images=[image],
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        
        labels = inputs["input_ids"].clone()
        labels[inputs["attention_mask"] == 0] = -100 
        
        processed_inputs.append({
            "input_ids": inputs["input_ids"][0],
            "attention_mask": inputs["attention_mask"][0],
            "pixel_values": inputs["pixel_values"],
            "image_grid_thw": inputs["image_grid_thw"],
            "labels": labels[0]
        })
    
    if not processed_inputs:
        return {k: [] for k in ['input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw', 'labels']}

    return {
        "input_ids": [x["input_ids"] for x in processed_inputs],
        "attention_mask": [x["attention_mask"] for x in processed_inputs],
        "pixel_values": [x["pixel_values"] for x in processed_inputs],
        "image_grid_thw": [x["image_grid_thw"] for x in processed_inputs],
        "labels": [x["labels"] for x in processed_inputs]
    }

class QwenDataCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        batch = {}
        batch["input_ids"] = torch.nn.utils.rnn.pad_sequence(
            [f["input_ids"] for f in features], batch_first=True, padding_value=self.processor.tokenizer.pad_token_id
        )
        batch["attention_mask"] = torch.nn.utils.rnn.pad_sequence(
            [f["attention_mask"] for f in features], batch_first=True, padding_value=0
        )
        batch["labels"] = torch.nn.utils.rnn.pad_sequence(
            [f["labels"] for f in features], batch_first=True, padding_value=-100
        )

        batch["pixel_values"] = torch.cat([f["pixel_values"] for f in features], dim=0)
        batch["image_grid_thw"] = torch.cat([f["image_grid_thw"] for f in features], dim=0)
        
        return batch

def train_model():
    """Handles the model training process."""
    print("\n--- Starting Model Fine-Tuning ---")
    model = setup_model_for_training()
    
    raw_dataset = load_dataset("csv", data_files=CSV_PATH, split="train")
    raw_dataset.set_transform(load_and_format_data)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=3,
        learning_rate=2e-3,
        logging_steps=10,
        save_strategy="epoch",
        fp16=True, 
        remove_unused_columns=False, 
        gradient_checkpointing=True,
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=raw_dataset,
        data_collator=QwenDataCollator(processor),
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    print(f"\nTraining complete. LoRA adapter saved to: {OUTPUT_DIR}")

def merge_model():
    print("\n--- Starting Model Merging ---")

    print(f"Loading base model from {MODEL_ID}...")
    base_model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16, 
        device_map="auto" 
    )

    if not os.path.exists(OUTPUT_DIR):
        print(f"Error: LoRA adapter directory not found at {OUTPUT_DIR}. Cannot merge.")
        return

    print(f"Loading LoRA adapter from {OUTPUT_DIR}...")
    peft_model = PeftModel.from_pretrained(base_model, OUTPUT_DIR)

    print("Merging and unloading LoRA weights...")
    merged_model = peft_model.merge_and_unload()
    merged_model.eval()

    os.makedirs(MERGED_MODEL_DIR, exist_ok=True)
    merged_model.save_pretrained(MERGED_MODEL_DIR)

    processor.save_pretrained(MERGED_MODEL_DIR) 

    print(f"Merged model saved successfully to: {MERGED_MODEL_DIR}")

if __name__ == "__main__":
    train_model()

    merge_model()