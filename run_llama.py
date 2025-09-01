import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# --- CHANGE 1: Update the model ID to the base model you have access to ---
model_id = "meta-llama/Llama-3.1-8B"

# Load the tokenizer and model from the hub
# This should now start the download without a permission error
print(f"Loading model: {model_id}...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
print("Model loaded successfully!")

# --- CHANGE 2: Use a simple, direct prompt instead of the chat template ---
prompt = "The capital of Indonesia is" # A simple prompt for text completion

# Convert the prompt to the format the model expects (input_ids)
input_ids = tokenizer.encode(prompt, return_tensors="pt").to(model.device)

# Generate the response
outputs = model.generate(
    input_ids,
    max_new_tokens=50, # Keep it short for a simple completion
)
response = outputs[0]
print("\n--- Llama 3.1 Base Model Response ---")
print(tokenizer.decode(response, skip_special_tokens=True))