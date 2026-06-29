# install the library

#!pip install vllm

# sarver startup

#!python -m vllm.entrypoints.openai.api_server \--model Qwen/Qwen2.5-7B-Instruct

#test

#!curl http://localhost:8000/v1/models

#run 

from openai import OpenAI

client = OpenAI(

    base_url="http://localhost:8000/v1",

    api_key="EMPTY"

)

response = client.chat.completions.create(

    model="Qwen/Qwen2.5-7B-Instruct",

    messages=[

        {

            "role":"user",

            "content":"Explain Machine Learning"

        }

    ]

)

print(response.choices[0].message.content)

