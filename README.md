# 🩺 Clinical Diagnostic RAG System

**An AI-powered diagnostic assistant that leverages Retrieval-Augmented Generation (RAG) to analyze patient symptoms against historical clinical data (MIMIC-IV) and provide grounded medical reasoning.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1XW7FZUfP1zAFqQC4xpCAJfh-BaDefSjN?usp=sharing)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Library](https://img.shields.io/badge/Library-LangChain%20%7C%20Transformers-green)
![Model](https://img.shields.io/badge/Model-Llama--3--8B-purple)

---

## 📖 Project Overview

In clinical settings, accurate diagnosis relies heavily on analyzing past patient history and similar cases. Standard LLMs (like GPT-4 or Llama-3) often hallucinate when dealing with specific medical data they haven't memorized perfectly.

This project implements a **RAG Pipeline** that:
1.  **Retrieves** relevant past patient records from the **MIMIC-IV-Ext** dataset based on symptom similarity.
2.  **Augments** a generative model (Meta Llama-3-8B) with this retrieved context.
3.  **Generates** a diagnosis based *strictly* on the provided evidence, reducing hallucinations.

---

## ⚙️ Architecture

The system follows a standard RAG workflow:

1.  **Data Ingestion:** Raw JSON clinical notes are cleaned and consolidated.
2.  **Indexing:** Text is converted into vector embeddings using `sentence-transformers/all-mpnet-base-v2` and stored in a **FAISS** vector database.
3.  **Retrieval:** When a user queries symptoms, the system fetches the Top-k most similar historical cases.
4.  **Generation:** **Llama-3-8B (4-bit quantized)** analyzes the retrieved cases to output a diagnosis.
5.  **UI:** A **Streamlit** frontend allows users to interact with the system easily.

---

## 🛠️ Tech Stack

* **Language:** Python
* **LLM:** Meta-Llama-3-8B-Instruct (Quantized via `bitsandbytes`)
* **Orchestration:** LangChain
* **Vector Database:** FAISS (Facebook AI Similarity Search)
* **Embeddings:** Sentence-Transformers (`all-mpnet-base-v2`)
* **Frontend:** Streamlit (tunneled via Cloudflare)
* **Dataset:** MIMIC-IV-Ext Direct (De-identified clinical notes)

---

## 🚀 Setup & Installation

### Option 1: Run in Google Colab (Recommended)
This project requires a GPU (T4 or higher) to run Llama-3 efficiently. The easiest way to run it is via the provided Notebook.

1.  Click the "Open in Colab" badge above.
2.  Upload the `mimic-iv-ext-direct-1.0.0.zip` dataset to the file explorer.
3.  Add your Hugging Face Token in **Cell 7** (Ensure you have accepted Llama-3 terms on Hugging Face).
4.  Run all cells sequentially.

### Option 2: Local Installation
If you have a local GPU (NVIDIA with 12GB+ VRAM), follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/clinical-rag.git](https://github.com/your-username/clinical-rag.git)
    cd clinical-rag
    ```

2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: Ensure requirements.txt includes: langchain, faiss-cpu, transformers, accelerate, bitsandbytes, pypdf, streamlit)*

3.  **Run the Notebook or Python Script:**
    Execute the preprocessing logic to build the vector index locally.

4.  **Launch the App:**
    ```bash
    streamlit run app.py
    ```
---

## 📂 Repository Structure

 ├── dataset_extracted/       # (Generated) Folder containing processed clinical notes
├── faiss_index_mimic/       # (Generated) Vector database index files
├── RAG_Diagnostic_System.ipynb  # Main Jupyter Notebook with full pipeline
├── app.py                   # Streamlit Frontend application code
├── requirements.txt         # List of python dependencies
└── README.md                # Project documentation

## 🧠 Methodology & Components

### 1. Data Preprocessing
The MIMIC-IV dataset consists of complex nested JSON files. The preprocessing script (`Cell 4` in notebook) traverses the directory, extracts relevant sections (Input, Observation, Diagnosis), and merges them into a single textual representation for embedding.

### 2. Retriever Component
We utilize **Dense Retrieval**.
* **Model:** `all-mpnet-base-v2` is used for its high performance on semantic similarity tasks.
* **Index:** FAISS is used for efficient similarity search. We chunk documents into 1000-character segments to optimize context window usage.

### 3. Generative Component (The "Doctor")
We use **Meta-Llama-3-8B-Instruct**.
* **Quantization:** To fit the model on a T4 GPU (15GB VRAM), we employ **4-bit quantization (NF4)** using `bitsandbytes`.
* **Prompt Engineering:** A strict system prompt forces the model to act as a diagnostic assistant and use *only* retrieved context, preventing it from using outside knowledge to hallucinate diagnoses.

### 4. Evaluation
We performed a qualitative evaluation using a "User Simulation" loop. We tested the system against synthetic scenarios (e.g., "Flu symptoms", "Abdominal pain") and used the LLM itself to score the responses on **Relevance** and **Grounding**.

---

## 📸 Screenshots

### 1. Diagnostic Interface
*The system diagnosing a Viral Pneumonia case based on retrieved evidence.*

![flu1](https://github.com/user-attachments/assets/7b85617d-5e85-4810-848c-3299adb0307d)
![flu2](https://github.com/user-attachments/assets/6029fe96-8052-435b-90fc-b02acc73c180)



### 2. Retrieval Evidence
*The system displaying the matched historical documents used for reasoning.*


![chestpain](https://github.com/user-attachments/assets/7b0ba293-6a76-4c73-a1a0-321e445490df)

![abdonimal pain](https://github.com/user-attachments/assets/21fd2b93-0f5e-427b-b216-eb1cdf82b7de)




---

## ⚠️ Ethical Considerations & Limitations

* **Privacy:** The data used (MIMIC-IV) is de-identified to protect patient privacy (HIPAA compliant). No real patient data was used in testing.
* **Medical Advice:** This system is a **proof-of-concept for research purposes only**. It is not a licensed medical device and should not be used for actual diagnosis or treatment without professional oversight.
* **Hallucinations:** While RAG reduces hallucinations, they can still occur if the retrieved context is irrelevant.

---

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request for improvements.

---

## 📜 License

This project uses the MIMIC-IV dataset (PhysioNet Credentialed Access required). Code is licensed under MIT License.

