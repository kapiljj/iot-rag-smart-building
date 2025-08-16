import gradio as gr
import pandas as pd
import numpy as np
import time
import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- Global Variables ---
vector_store = None
document_chunks = None

# --- 1. Data Ingestion and Processing ---

def process_documents(files):
    """
    Loads and processes uploaded PDF files.
    - Extracts text from PDFs.
    - Splits text into smaller chunks.
    - Creates a vector store using ChromaDB.
    """
    global vector_store, document_chunks
    if not files:
        return "Please upload at least one document to begin."

    # Create a temporary directory to store uploaded files
    if not os.path.exists("temp_docs"):
        os.makedirs("temp_docs")

    # Save uploaded files to the temporary directory
    file_paths = []
    for file in files:
        file_path = os.path.join("temp_docs", os.path.basename(file.name))
        with open(file_path, "wb") as f:
            f.write(file.read())
        file_paths.append(file_path)

    # Load documents using PyPDFLoader
    all_docs = []
    for file_path in file_paths:
        loader = PyPDFLoader(file_path)
        all_docs.extend(loader.load())

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    document_chunks = text_splitter.split_documents(all_docs)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Create vector store with ChromaDB
    vector_store = Chroma.from_documents(document_chunks, embeddings)

    return f"Successfully processed {len(all_docs)} documents."

# --- 2. Real-time IoT Sensor Data Simulation ---

def get_sensor_data():
    """
    Simulates real-time IoT sensor data for a smart building.
    """
    # HVAC Data
    hvac_temp = np.random.uniform(20.0, 24.0)
    hvac_humidity = np.random.uniform(40.0, 60.0)
    hvac_vibration = np.random.uniform(0.1, 0.5)

    # Lighting Data
    lighting_energy = np.random.uniform(500.0, 800.0)
    lighting_occupancy = np.random.choice(["Occupied", "Unoccupied"])

    # Elevator Data
    elevator_status = np.random.choice(["Operational", "Maintenance"])
    elevator_trips = np.random.randint(100, 500)

    sensor_df = pd.DataFrame({
        "System": ["HVAC", "HVAC", "HVAC", "Lighting", "Lighting", "Elevator", "Elevator"],
        "Metric": ["Temperature (°C)", "Humidity (%)", "Vibration (g)", "Energy (kWh)", "Occupancy", "Status", "Trips Today"],
        "Value": [f"{hvac_temp:.2f}", f"{hvac_humidity:.2f}", f"{hvac_vibration:.3f}", f"{lighting_energy:.2f}", lighting_occupancy, elevator_status, elevator_trips]
    })
    return sensor_df

# --- 3. RAG System for Answering Queries ---

def answer_query(query, chat_history):
    """
    Answers a user's query using the RAG system.
    - Retrieves relevant documents from the vector store.
    - Combines documents with sensor data and the query.
    - Generates a response.
    """
    if vector_store is None:
        return "Please upload and process documents before asking a question."

    # Retrieve relevant documents
    retriever = vector_store.as_retriever()
    relevant_docs = retriever.get_relevant_documents(query)
    context = "\n".join([doc.page_content for doc in relevant_docs])

    # Get current sensor data
    sensor_data = get_sensor_data()
    sensor_context = sensor_data.to_string()

    # Create the prompt
    prompt = f"""
    You are an AI assistant for a smart building. Your task is to provide predictive maintenance insights and operational optimization recommendations.

    Here is the relevant information from the maintenance manuals and building specifications:
    ---
    {context}
    ---

    Here is the current real-time sensor data:
    ---
    {sensor_context}
    ---

    Based on all of this information, please answer the following question: "{query}"
    """

    # In a real application, you would pass this prompt to a large language model.
    # For this demo, we will simulate a response.
    simulated_response = f"Based on the provided documents and real-time sensor data, here is the answer to your query about '{query}':\n\n"
    if "vibration" in query.lower() and "hvac" in query.lower():
        simulated_response += "The current HVAC vibration level is slightly elevated. The maintenance manual suggests checking the fan belt tension. I recommend scheduling a maintenance check within the next 48 hours to prevent potential failure."
    elif "energy" in query.lower() and "lighting" in query.lower():
        simulated_response += "The lighting system's energy consumption is within normal parameters. To optimize, the building specifications suggest dimming lights in unoccupied areas by an additional 10%."
    else:
        simulated_response += "I have analyzed the relevant documents and sensor data. Please provide a more specific query for a detailed recommendation."

    chat_history.append((query, simulated_response))
    return "", chat_history

# --- 4. Gradio User Interface ---

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🏢 IoT Sensor Data RAG for Smart Buildings")
    gr.Markdown("Upload maintenance manuals and building specifications, then ask questions to get predictive maintenance insights.")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("## 1. Upload Documents")
            file_uploader = gr.File(label="Upload PDFs", file_count="multiple", file_types=[".pdf"])
            process_button = gr.Button("Process Documents")
            process_status = gr.Textbox(label="Processing Status", interactive=False)

        with gr.Column(scale=2):
            gr.Markdown("## 2. Real-time Sensor Data")
            sensor_dashboard = gr.DataFrame(label="Live Sensor Feed", value=get_sensor_data, every=5)

    gr.Markdown("## 3. Ask a Question")
    chatbot = gr.Chatbot()
    msg = gr.Textbox(label="Your Question")
    clear = gr.ClearButton([msg, chatbot])

    # --- Event Handlers ---
    process_button.click(process_documents, inputs=file_uploader, outputs=process_status)
    msg.submit(answer_query, [msg, chatbot], [msg, chatbot])

if __name__ == "__main__":
    demo.launch(debug=True)
