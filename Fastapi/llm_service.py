response = client.chat.completions.create(

    model="Qwen/Qwen2.5-7B-Instruct",

    messages=[

        {

            "role":"user",

            "content":"Tell me a story"

        }

    ],

    stream=True

)

for chunk in response:

    print(

        chunk.choices[0].delta.content,

        end=""

    )