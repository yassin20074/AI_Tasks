# install the library

#!pip install chromadb


# create client

import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

# vreate a collection


collection = client.create_collection(
    name="documents"
)


# add a data

collection.add(

    ids=[

        "1",

        "2",

        "3"

    ],

    documents=[

        "Artificial Intelligence",

        "Machine Learning",

        "Football"

    ]

)

# search

result = collection.query(

    query_texts=[

        "AI"

    ],

    n_results=2

)

print(result)

# add metadata

collection.add(

    ids=["4"],

    documents=["Python Programming"],

    metadatas=[

        {

            "source":"book",

            "page":25

        }

    ]

)
