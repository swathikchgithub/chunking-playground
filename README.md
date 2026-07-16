# ⚡ Enterprise RAG Chunking & Retrieval Visualizer

An interactive, containerized systems engineering playground built with **Streamlit** and hosted on **Railway**. This application visualizes how document ingestion, splitting strategies, and embedding models directly impact vector search performance in enterprise Retrieval-Augmented Generation (RAG) pipelines.

---

## 🚀 Live Demo
🔗 **[Insert Your Live Railway URL Here]**

---

## 📖 System Architecture & Concept

In a production-grade RAG pipeline, how raw text is broken down into numerical vectors (embeddings) determines the ultimate relevancy of the LLM generation. This playground compares the systems-level trade-offs of three primary chunking strategies and simulates real-time vector database retrieval using an in-memory index.

### ✂️ Chunking Strategies Compared

1. **Fixed-Size Character Chunking**
   * **How it works:** Hard split of text by a strict number of characters/tokens (with a sliding overlap window).
   * **Systems Trade-off:** High write-throughput and zero compute overhead during ingestion, but poor semantic retrieval due to structural sentence cutting.

2. **Recursive (Sentence-Based) Chunking**
   * **How it works:** Uses a hierarchy of separators (`\n\n`, `\n`, `.`, ` `) to keep complete sentences and paragraphs intact.
   * **Systems Trade-off:** The industry baseline standard. Substantially increases retrieval quality without requiring expensive machine learning models during document parsing.

3. **Semantic Chunking**
   * **How it works:** Vectorizes individual sentences using `all-MiniLM-L6-v2` and monitors the cosine similarity of subsequent sentence vectors. A split is made when semantic drift exceeds a custom threshold.
   * **Systems Trade-off:** Maximum retrieval precision. However, it is highly resource-intensive and requires significant GPU/CPU overhead during ingestion.

---

## 🛠️ Features

* **10 Pre-loaded Systems Scenarios:** Instantly load highly technical documents (RAID levels, Virtualization Hypervisors, Microservices, DB replication) to see how various data structures split.
* **Interactive Parameters:** Tweak chunk sizes, overlap margins, or semantic thresholds via the sidebar and watch the layout adapt in real-time.
* **In-Memory Vector Search:** Type a custom query or select a pre-loaded question to see the app compute Cosine Similarity:
  
  $$\text{Cosine Similarity} = \frac{A \cdot B}{\|A\| \|B\|}$$

* **Visual UI Polish:** Features smooth CSS fade-in animations, hover states on chunks, and a pulsating border to highlight top-ranked matches.
* **Systems Scale Analysis:** Read the dynamically rendered architectural breakdown of your active strategy directly under your search results.

---

## 📦 Local Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/swathikchgithub/chunking-playground.git](https://github.com/swathikchgithub/chunking-playground.git)
   cd chunking-playground

2. Set up a virtual environment:
python3 -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

3. Install dependencies:
pip install -r requirements.txt

4. Run the app locally:
streamlit run app.py

