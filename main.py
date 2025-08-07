from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

from vector import retriever

model = OllamaLLM(model="llama3.2")

template = """
you are an Morket volume tracker bot. help in alalyzing and providing the appopriate values for the given questions. here the quanity is the sales so when asked aboutt sales give that.
give a small one line answer
here are some relavent reviews: {sales}

here are some questions: {question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print("\n\nEnter question for the chatbot:(type q to exit)")
    question = input()
    if question == "q":
        break
    
    sales = retriever.invoke(question)
    result = chain.invoke({"sales": sales,"question":question})
    print(result)
