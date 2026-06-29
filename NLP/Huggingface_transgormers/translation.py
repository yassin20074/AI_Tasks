from transformers import pipeline

translator = pipeline(
    "translation_en_to_fr",
    model="Helsinki-NLP/opus-mt-en-fr"
)

 
yassin= translator(
        "Artificial Intelligence is amazing"
    )

print(yassin)