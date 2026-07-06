from transformers import GPT2Tokenizer, GPT2LMHeadModel

# Load model
tokenizer = GPT2Tokenizer.from_pretrained("./gpt2-finetuned")
model = GPT2LMHeadModel.from_pretrained("./gpt2-finetuned")

prompt = input("Enter your prompt: ")

inputs = tokenizer(prompt, return_tensors="pt")

output = model.generate(
    **inputs,
    max_length=100,
    temperature=0.8,
    top_k=50,
    top_p=0.95,
    do_sample=True,
    num_return_sequences=1,
    pad_token_id=tokenizer.eos_token_id,
)

print("\nGenerated Text:\n")
print(tokenizer.decode(output[0], skip_special_tokens=True))