from sentence_transformers import SentenceTransformer

model = SentenceTransformer(

    "BAAI/bge-small-en-v1.5"

)

text = [

    "Artificial Intelligence",

    "Machine Learning",

    "Football"

]

embeddings = model.encode(text)

print(embeddings.shape)