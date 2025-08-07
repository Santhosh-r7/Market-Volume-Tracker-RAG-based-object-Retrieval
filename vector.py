from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os 
import pandas as pd

df = pd.read_csv("company_sales_data_modified.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_loc = "./chroma_db"
add_documents = not os.path.exists(db_loc)

if add_documents == True:
    documents = []
    ids = []

    for i, row in df.iterrows():
        document = Document(
            page_content = str(row["company_name"]) + " " + str(row["option"]) + " " + str(row["year"]) + " " + str(row["quarter"]) + " " + str(row["month"]) + " " + str(row["quantity"]),
            id = str(i)
        )
        ids.append(str(i))
        documents.append(document)

vector_store = Chroma(
    collection_name = "restaurant_reviews",
    persist_directory = db_loc,
    embedding_function = embeddings
)

if add_documents:
    vector_store.add_documents(documents=documents,ids=ids)

retriever = vector_store.as_retriever(
    search_kwargs = {"k":2}
)