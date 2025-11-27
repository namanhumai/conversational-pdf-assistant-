!pip install pypdf


import os
import glob
import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go


from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from sklearn.manifold import TSNE
from langchain.memory  import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain 
from langchain.embeddings import HuggingFaceEmbeddings

MODEL = "gemma3"
db_name = "vector_db"

pdf_files = {"Your File": "sample.pdf"}

documents = []
for label, path in pdf_files.items():
    loader = PyPDFLoader(path)
    docs = loader.load()
    for doc in docs:
        doc.metadata["source"] = label
    documents.extend(docs)
    
text_splitter = CharacterTextSplitter(chunk_size=800, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)

print(f"Total number of chuks: {len(chunks)}")
print(f"PDF Sources: {set(doc.metadata['source'] for doc in documents)}")

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

if os.path.exists(db_name):
    Chroma(persist_directory=db_name, embedding_function=embeddings).delete_collection()
vectorstore = Chroma.from_documents(documents = chunks, embedding=embeddings, persist_directory=db_name)
print(f"Vectorstore created wit {vectorstore._collection.count()}documents")


collection = vectorstore._collection
sample_embedding = collection.get(limit=1, include=["embeddings"])
dimensions= len(sample_embedding)
print(f"The vectors have {dimensions:,} dimensions")

result = collection.get(include=['embeddings', 'documents', 'metadatas'])
vectors = np.array(result['embeddings'])
documents = result['documents']
metadatas = result['metadatas']
source = [metadata['source'] for metadata in metadatas]
colors = [['blue', 'green'][['LLM_FINE_TUNING', 'DEEP_LEARNING'].index(t)] for t in source]

tsne = TSNE(n_components=3, random_state=42)
reduced_vectors = tsne.fit_transform(vectors)

fig = go.Figure(data=[go.Scatter3d(
    x = reduced_vectors[:,0],
    y = reduced_vectors[:,1],
    z = reduced_vectors[:,2],
    mode = 'markers',
    marker=dict(size=5, color=colors, opacity=0.8),
    text=[f"Type: {t}<br>Text: {d[:100]}..." for t, d in zip(source, documents)],
    hoverinfo = 'text'
)])

fig.update_layout(
    title = '3D Chroma Vector Store Visualization',
    scene = dict(xaxis_title='x', yaxis_title='y', zaxis_title='z'),
    width = 900,
    height = 700,
    margin = dict(r=20, b=10, t=40)
)
fig.show()

llm = Ollama(model=MODEL, temperature=0.7)
memory = ConversationBufferMemory(memory_key = 'chat_history', return_messages = True)
retriever = vectorstore.as_retriever()
conversation_chain = ConversationalRetrievalChain.from_llm(llm=llm, retriever=retriever, memory = memory)


query = "what is the use of hugging face?"
result = conversation_chain.invoke({"question":query})
print(result["answer"])

memory = ConversationBufferMemory(memory_key = 'chat_history', return_messages=True)
conversation_chain = ConversationalRetrievalChain.from_llm(llm=llm, retriever=retriever, memory=memory)

def chat(question, history):
    result = conversation_chain.invoke({"question":question})
    return result ["answer"]

view = gr.ChatInterface(chat, type="messages").launch(inbrowser=True)