from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="gpt2"
)

result = generator(
    "Artificial Intelligence is",
    max_new_tokens=50,
    temperature=0.7,
    do_sample=True
)

print(result[0]["generated_text"])