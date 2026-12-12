import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_pinecone import PineconeVectorStore
import langchain.chat_models as chat_models
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ChatMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter

load_dotenv()

embeddings = OllamaEmbeddings(model="embeddinggemma-2", dimensions=768)
llm = ChatOllama(model="gemma4", temperature=0)
vectorStore = PineconeVectorStore(embedding=embeddings, index_name=os.environ["INDEX_NAME"])
retriever = vectorStore.as_retriever(search_kwargs={"k": 3})
prompt = ChatPromptTemplate.from_template("""
Answer the question based on the context below.
{context}
question: {question}
provide a detailed answer.
""")


def format_docs(docs):
    """Format the documents into a string for the prompt."""
    return "\n\n".join([doc.page_content for doc in docs])


def retrieve_and_answer(question):
    """Retrieve relevant documents and answer the question."""
    docs = retriever.invoke(question)
    context = format_docs(docs)
    template = prompt.format_messages(context=context, question=question)
    response = llm.invoke(template)
    return response.content


def retrieve_via_lcel():
    """Retrieve relevant documents and answer the question using LLMChain.
    Advantage -
    - Can use output parser to parse the response into structured format.
    - Can use callbacks to log the response.
    """
    chain = ((RunnablePassthrough.assign(context=itemgetter("question") | retriever | format_docs))
             | prompt | llm | StrOutputParser())
    return chain


if __name__ == "__main__":
    question = "what is the pinecone db in context of vector databases?"
    print(f"Question: {question}")

    # Retrieve relevant documents and answer the question
    # raw_response = llm.invoke([HumanMessage(content=question)])
    # print(raw_response.content)

    # Retrieve relevant documents and answer the question using the retriever
    #answer = retrieve_and_answer(question)
    # print(f"Answer: {answer}")

    # Retrieve relevant documents and answer the question using LLMChain
    chain = retrieve_via_lcel()
    chain_response = chain.invoke({"question": question})
    print(f"Chain Response: {chain_response}")
