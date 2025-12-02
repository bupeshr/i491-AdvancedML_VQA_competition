import torch
import pandas as pd
import os
import re 
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image


# please change the config based on your requirement
OUTPUT_DIR = "./qwen2-vl_3epoch_final" #"./qwen2-vl-clevrx"
MERGED_MODEL_DIR = os.path.join(OUTPUT_DIR, "merged_final_model")
DATA_ROOT = "./custom_dataset"
TEST_IMG_DIR = os.path.join(DATA_ROOT, "test") 
TEST_CSV_PATH = os.path.join(DATA_ROOT, "test_non_labels.csv")
FINAL_FILE_PATH = os.path.join(OUTPUT_DIR, "final_submission.csv")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("--- Starting Final Test Submission Generation ---")


try:
    test_processor = AutoProcessor.from_pretrained(MERGED_MODEL_DIR, fix_mistral_regex=True)
    test_model = AutoModelForImageTextToText.from_pretrained(
        MERGED_MODEL_DIR,
        torch_dtype=torch.float16,
        device_map=DEVICE 
    ).eval()
    print("Successfully loaded merged model for submission.")
except Exception as e:
    print(f"Error loading merged model: {e}")
    exit()

try:
    test_df = pd.read_csv(TEST_CSV_PATH)
    print(f"Successfully loaded {len(test_df)} test samples from {TEST_CSV_PATH}")
except Exception as e:
    print(f"Error loading test CSV: {e}")
    exit()

def generate_prediction_for_submission(sample_data, model, processor):
    img_filename = sample_data['file'] 
    question = sample_data['question']
    
    img_path = os.path.join(TEST_IMG_DIR, img_filename)
    
    try:
        image = Image.open(img_path).convert("RGB")
    except Exception:
        return "N/A", "Image file not found for this test sample."

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": f"{question}\nProvide the answer and a short explanation."},
            ],
        }
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt",
    ).to(DEVICE)
    
    with torch.no_grad():
        output = model.generate(
            **inputs, 
            max_new_tokens=128,
            do_sample=False, 
            pad_token_id=processor.tokenizer.eos_token_id 
        )
    
    generated_ids = output[0][inputs['input_ids'].shape[1]:]
    full_prediction = processor.decode(generated_ids, skip_special_tokens=True).strip()

    answer = ""
    explanation = ""

    ans_match = re.search(r"Answer:\s*(.*?)(?:\n|Explanation:|$)", full_prediction, re.IGNORECASE | re.DOTALL)
    expl_match = re.search(r"Explanation:\s*(.*)", full_prediction, re.IGNORECASE | re.DOTALL)
    
    if ans_match:
        answer = ans_match.group(1).strip()
    if expl_match:
        explanation = expl_match.group(1).strip()
    
    if not answer and not explanation:
        explanation = full_prediction
    elif not answer:
        answer = "N/A"
        
    return answer, explanation



submission_data = []

for index, row in test_df.iterrows():
    sample_id = row['id']
    answer, explanation = generate_prediction_for_submission(row, test_model, test_processor)
    
    submission_data.append({
        'id': sample_id,
        'answer': answer,
        'explanation': explanation
    })
    
    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1} / {len(test_df)} samples. Current Answer: '{answer}'")

submission_df = pd.DataFrame(submission_data)
submission_df.to_csv(FILE_FILE_PATH, index=False)

print(f"\n Submission file generated successfully at: {FINAL_FILE_PATH}")
print("Ready for submission!")