import streamlit as st
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

# Page Configuration
st.set_page_config(page_title="⚡ Enterprise RAG Chunking & Retrieval Visualizer", layout="wide")
st.title("✂️ Semantic Chunking & Vector Search Playground")
st.markdown("Visualize how different chunking techniques structure your documents for RAG pipelines.")

# --- HELP & QUICK START GUIDE (Collapsible Expander) ---
with st.expander("📖 Quick Start Guide & System Architecture (Click to Expand)", expanded=True):
    st.markdown("""
    ### Welcome to the RAG Chunking Playground! 🚀
    This interactive tool demonstrates how document ingestion strategy directly impacts vector search performance in enterprise Retrieval-Augmented Generation (RAG) pipelines.
    
    #### 🛠️ How to use this app in 3 steps:
    1. **Select a Scenario:** Choose one of the 10 pre-loaded systems engineering scenarios from the dropdown below (or edit/paste your own text).
    2. **Tweak the Strategy (Left Sidebar):** * **Fixed-size:** Splits blindly by characters. Look how it cuts words/sentences in half!
        * **Recursive:** Respects structural punctuation but splits arbitrarily when size limit is reached.
        * **Semantic:** Uses an embedding model (`all-MiniLM-L6-v2`) to measure semantic drift between sentences, splitting only when the topic actually shifts.
    3. **Simulate Vector Search:** Scroll to the bottom, select a pre-loaded query (or write your own), and watch the in-memory vector database calculate cosine similarity to retrieve the most relevant chunks in real-time.
    
    #### 💡 Systems Engineering Talking Points:
    * **Ingestion Cost vs. Retrieval Quality:** Semantic chunking requires running embedding inference on every single sentence during ingestion (expensive), but prevents critical context boundaries from being destroyed, leading to higher retrieval precision.
    * **Math Behind the Match:** Vector similarity is computed using the cosine similarity formula:
    """)
    st.code("Cosine Similarity = (A • B) / (||A|| ||B||)", language="text")
    st.markdown("""
    This measures the angle between the query vector and chunk vectors in a 384-dimensional space.
    """)

# --- INJECT CUSTOM CSS FOR ANIMATIONS ---
st.markdown(
    """
    <style>
    /* Keyframes for fade-in and slide-up effects */
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(15px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Target the chunk containers with a smooth hover effect and entrance animation */
    .animated-chunk {
        animation: fadeInUp 0.5s ease-out forwards;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .animated-chunk:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }

    /* Specific pulse effect for high-score matches */
    @keyframes pulse-border {
        0% { border-color: rgba(46, 204, 113, 0.4); }
        50% { border-color: rgba(46, 204, 113, 1); }
        100% { border-color: rgba(46, 204, 113, 0.4); }
    }

    .top-match-card {
        animation: fadeInUp 0.4s ease-out forwards, pulse-border 2s infinite ease-in-out;
        transition: transform 0.2s ease;
    }
    
    .top-match-card:hover {
        transform: scale(1.01);
    }

    /* Styling for the architectural analysis card */
    .architecture-box {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 20px;
        border-left: 5px solid #4a5568;
        margin-top: 15px;
        color: #2d3748;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Initialize the lightweight Embedding Model (cached so it only loads once)
@st.cache_resource
def load_embedding_model():
    # MiniLM is lightweight, fast, and highly accurate for comparing sentences
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_embedding_model()

# --- SIDEBAR CONFIGURATION ---
st.sidebar.header("🔧 Splitter Settings")
strategy = st.sidebar.selectbox(
    "Select Strategy", 
    ["Fixed-size Character", "Recursive (Sentence-based)", "Semantic Chunking"]
)

if strategy != "Semantic Chunking":
    chunk_size = st.sidebar.slider("Chunk Size (Characters)", 50, 1000, 300, step=10)
    chunk_overlap = st.sidebar.slider("Chunk Overlap (Characters)", 0, 200, 50, step=5)
else:
    # Semantic parameters
    similarity_threshold = st.sidebar.slider(
        "Semantic Similarity Threshold", 
        0.0, 1.0, 0.6, step=0.05,
        help="How similar two sentences must be to remain in the same chunk."
    )

# --- STEP 3: PRE-LOADED SYSTEMS SCENARIOS (10 Examples) ---
scenarios = {
    "1. Microservices vs. Monoliths": (
        "Microservices architecture splits a monolithic application into small, independent services. "
        "Each service runs its own unique process and communicates using lightweight protocols like HTTP/REST or gRPC. "
        "This decouples development teams and allows individual services to scale independently based on demand. "
        "For instance, a payment service can be scaled up during peak sales without scaling the entire application.\n\n"
        "However, distributed systems introduce significant network complexity and data consistency challenges. "
        "Since services maintain their own databases, achieving transactions across boundaries requires complex patterns. "
        "Engineers often use the Saga Pattern or two-phase commits to manage state across these distributed nodes. "
        "Monitoring also becomes critical, requiring centralized logging and distributed tracing tools like Jaeger."
    ),
    "2. Hypervisors (Type-1 vs. Type-2)": (
        "A Type-1 hypervisor, also known as a bare-metal hypervisor, runs directly on the host's physical hardware. "
        "Because it does not run on top of an operating system, it offers high performance, excellent security, and direct resource control. "
        "Examples include VMware ESXi, Linux KVM, and Microsoft Hyper-V. These are ideal for enterprise data centers.\n\n"
        "A Type-2 hypervisor, or hosted hypervisor, runs as an application on top of an existing host operating system. "
        "While they are much easier to set up and configure for local software development, they suffer from a performance penalty. "
        "This overhead exists because physical hardware requests must pass through both the guest OS, the hypervisor, and the host OS. "
        "Common examples of Type-2 hypervisors include VirtualBox, VMware Workstation, and Parallels Desktop."
    ),
    "3. Database Replication Strategies": (
        "Synchronous database replication guarantees that data is written to both the primary and replica nodes before confirming success to the client. "
        "This ensures strong consistency and zero data loss in the event of a failover. "
        "However, it introduces significant write latency, as the transaction must wait for network round-trips to all replicas.\n\n"
        "Asynchronous replication, on the other hand, acknowledges the write as soon as it is committed to the primary node. "
        "The data is then copied to the replicas in the background. "
        "While this approach maximizes write throughput and minimizes latency, it introduces a window of potential data loss. "
        "If the primary node crashes before the replica receives the updates, some committed transactions may be lost forever."
    ),
    "4. REST vs. gRPC Protocols": (
        "REST is an architectural style that relies on stateless HTTP methods (GET, POST, PUT, DELETE) and typically exchanges JSON data. "
        "It is highly readable, universally supported by web browsers, and easy to debug. "
        "However, HTTP/1.1 head-of-line blocking and bulky text-based JSON payloads make it less efficient for high-throughput service communication.\n\n"
        "gRPC is a high-performance, open-source RPC framework developed by Google. "
        "It utilizes HTTP/2 for bidirectional streaming, multiplexing requests over a single TCP connection, and uses Protocol Buffers (Protobuf) for serialization. "
        "Protobuf serializes payload messages into a compact binary format, making gRPC significantly faster and more network-efficient than REST."
    ),
    "5. RAID Storage Levels": (
        "RAID 0 utilizes striping, splitting data evenly across two or more disks without parity or redundancy. "
        "It offers the highest read and write performance, but a single drive failure results in complete data loss.\n\n"
        "RAID 1 utilizes mirroring, replicating the exact same data onto two or more drives. "
        "It provides high read speeds and excellent fault tolerance, but has a 100% capacity overhead because storage capacity is halved.\n\n"
        "RAID 5 utilizes block-level striping with distributed parity. "
        "It requires a minimum of three disks and can survive a single disk failure without losing data, offering a balance of performance and capacity.\n\n"
        "RAID 10 combines RAID 1 and RAID 0, striping data across mirrored pairs of disks to deliver both maximum performance and high fault tolerance."
    ),
    "6. Containers vs. Virtual Machines": (
        "Virtual Machines (VMs) run on a hypervisor, and each VM contains a complete copy of a guest operating system, virtual hardware drivers, and applications. "
        "This heavy architecture provides strong isolation boundaries but leads to slow boot times and heavy CPU, memory, and storage footprints.\n\n"
        "Containers share the host operating system's kernel and isolate the application processes using Linux namespaces and cgroups. "
        "Without the overhead of a guest OS, containers boot in milliseconds, use significantly fewer resources, and are highly portable. "
        "This lightweight nature makes them the standard unit of deployment for modern cloud-native applications."
    ),
    "7. Solid-State Drives (SSD) vs. Hard Disk Drives (HDD)": (
        "Hard Disk Drives (HDDs) use spinning magnetic platters and a mechanical read/write head to access data. "
        "This mechanical design limits their performance, resulting in high seek latencies and vulnerability to physical damage from drops or vibration.\n\n"
        "Solid-State Drives (SSDs) read and write data electronically using flash memory cells, resulting in near-instantaneous seek times. "
        "While NVMe SSDs utilize the high-speed PCIe bus to transfer gigabytes of data per second, they have limited write endurance. "
        "Over time, the physical oxide layers in flash memory cells degrade, eventually rendering the drive read-only."
    ),
    "8. Horizontal vs. Vertical Scaling": (
        "Vertical scaling, or scaling up, involves adding more resources—such as upgrading the CPU, RAM, or storage—to a single server. "
        "It is simple to implement and requires no software architectural changes, but is limited by the hard physical limits of hardware. "
        "It also creates a single point of failure if that individual machine goes down.\n\n"
        "Horizontal scaling, or scaling out, involves adding more independent servers to your pool of resources. "
        "By routing incoming traffic across multiple nodes using a load balancer, horizontal scaling offers near-infinite scalability. "
        "However, it introduces distributed database syncing issues and requires application state to be managed externally."
    ),
    "9. Symmetric vs. Asymmetric Encryption": (
        "Symmetric encryption uses the single identical key to both encrypt and decrypt data. "
        "Because the mathematical algorithms are relatively simple, symmetric encryption is extremely fast and ideal for securing large volumes of data. "
        "The primary challenge is key distribution—safely sharing the secret key between parties without interception.\n\n"
        "Asymmetric encryption solves this using a mathematically linked key pair: a public key for encryption and a private key for decryption. "
        "Anyone can use the public key to encrypt a message, but only the holder of the private key can decrypt it. "
        "However, these mathematical algorithms are highly resource-intensive, making them too slow for encrypting large payloads directly."
    ),
    "10. High Availability (HA) vs. Disaster Recovery (DR)": (
        "High Availability (HA) refers to designing a system to eliminate single points of failure so it remains operational during routine hardware glitches. "
        "It relies on redundant localized hardware, automated load balancing, and clustering to achieve target SLAs like 'four nines' (99.99%) uptime.\n\n"
        "Disaster Recovery (DR) is the broader strategy for restoring operations after a catastrophic event, such as a localized power grid failure or natural disaster. "
        "DR strategies are measured by Recovery Point Objective (RPO), which dictates acceptable data loss, and Recovery Time Objective (RTO), which dictates downtime. "
        "Achieving low RPO and RTO requires replicating backups across geographically separated data centers."
    )
}

# Scenario Dropdown in Main View
selected_scenario = st.selectbox("📚 Select a Systems Engineering Scenario:", list(scenarios.keys()))

# The text input is populated by the chosen scenario, but still editable!
text_input = st.text_area(
    "Edit or view the document text:", 
    value=scenarios[selected_scenario], 
    height=200
)

# --- CHUNKING LOGIC ---
chunks = []

if strategy == "Fixed-size Character":
    splitter = CharacterTextSplitter(separator="", chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_text(text_input)

elif strategy == "Recursive (Sentence-based)":
    # Checks structural boundaries first (\n\n, then \n, then spaces)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_text(text_input)

elif strategy == "Semantic Chunking":
    # 1. Split document into raw sentences
    sentences = [s.strip() + "." for s in text_input.split(".") if s.strip()]
    
    if len(sentences) > 1:
        # 2. Vectorize sentences
        embeddings = model.encode(sentences)
        
        # 3. Compute cosine similarities between consecutive sentences
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = cosine_similarity([embeddings[i]], [embeddings[i+1]])[0][0]
            similarities.append(sim)
        
        # 4. Group sentences into semantic chunks
        current_chunk = [sentences[0]]
        for i, sim in enumerate(similarities):
            # If similarity falls below the threshold, split!
            if sim < similarity_threshold:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentences[i+1]]
            else:
                current_chunk.append(sentences[i+1])
        chunks.append(" ".join(current_chunk))
    elif sentences:
        chunks = sentences

# --- VISUAL RENDERING ---
st.write(f"### Resulting Chunks ({len(chunks)} total)")

# Colors to visually separate chunks
colors = ["#FFD1DC", "#D6ECFA", "#E2F0D9", "#FFF2CC", "#F1E2FF", "#FFE5D9"]

for idx, chunk in enumerate(chunks):
    color = colors[idx % len(colors)]
    st.markdown(
        f'<div class="animated-chunk" style="background-color: {color}; padding: 15px; margin: 12px 0; border-radius: 8px; border-left: 5px solid rgba(0,0,0,0.15); color: black;">'
        f'<span style="font-weight: bold; font-size: 0.85em; opacity: 0.7;">CHUNK {idx + 1} ({len(chunk)} chars)</span><br/>'
        f'{chunk}'
        f'</div>', 
        unsafe_allow_html=True
    )

# --- STEP 4: VECTOR DATABASE & RETRIEVAL ---
st.write("---")
st.header("🔍 Simulate Vector Database Search")
st.markdown("Your chunks have been indexed! Select or write a query to run similarity retrieval.")

# Only run search if we have chunks
if chunks:
    # 1. Embed all the chunks (representing database indexing)
    with st.spinner("Indexing chunks into in-memory Vector DB..."):
        chunk_embeddings = model.encode(chunks)

    # 2. Dynamic Search Selection based on active Scenario
    suggested_queries = {
        "1. Microservices vs. Monoliths": [
            "How do microservices scale?",
            "What is the Saga Pattern?",
            "What are the data consistency challenges?"
        ],
        "2. Hypervisors (Type-1 vs. Type-2)": [
            "Which hypervisor runs directly on hardware?",
            "Give examples of Type-2 hypervisors.",
            "Why do Type-2 hypervisors have a performance penalty?"
        ],
        "3. Database Replication Strategies": [
            "What is synchronous replication latency?",
            "How does asynchronous replication work?",
            "What is the window of potential data loss?"
        ],
        "4. REST vs. gRPC Protocols": [
            "Why is gRPC faster than REST?",
            "What serialization format does gRPC use?",
            "What are the limitations of REST?"
        ],
        "5. RAID Storage Levels": [
            "What is block-level striping?",
            "How many disks are needed for RAID 5?",
            "Which RAID level has a 100% capacity overhead?"
        ],
        "6. Containers vs. Virtual Machines": [
            "How do containers achieve isolation?",
            "Why do Virtual Machines boot slower?",
            "What do containers share with the host OS?"
        ],
        "7. Solid-State Drives (SSD) vs. Hard Disk Drives (HDD)": [
            "Why do NVMe drives degrade?",
            "Why are HDDs vulnerable to physical damage?",
            "How do SSDs write data?"
        ],
        "8. Horizontal vs. Vertical Scaling": [
            "Single point of failure scaling",
            "What is vertical scaling?",
            "How does horizontal scaling route traffic?"
        ],
        "9. Symmetric vs. Asymmetric Encryption": [
            "Key distribution problem",
            "Which encryption is faster?",
            "How does asymmetric encryption use key pairs?"
        ],
        "10. High Availability (HA) vs. Disaster Recovery (DR)": [
            "Difference between RTO and RPO",
            "What is the goal of High Availability?",
            "How is Disaster Recovery measured?"
        ]
    }

    # Fetch active suggestions list
    active_suggestions = suggested_queries.get(selected_scenario, ["Generic search query"])
    
    # Render interactive radio query picker
    selected_query_option = st.radio(
        "Choose a query to execute:",
        options=active_suggestions + ["Type a custom query..."]
    )

    # If they select the custom option, display a manual text input box
    if selected_query_option == "Type a custom query...":
        query_input = st.text_input("Enter your custom search query:", placeholder="Write your own query here...")
    else:
        query_input = selected_query_option
    
    if query_input:
        # 3. Embed the search query
        query_embedding = model.encode([query_input])

        # 4. Compute Cosine Similarity between Query and all Chunks
        similarities = cosine_similarity(query_embedding, chunk_embeddings)[0]

        # 5. Rank the results
        ranked_indices = np.argsort(similarities)[::-1]  # Sort descending

        st.write("### 🎯 Top Matching Chunks")
        
        # Display top 2 matches
        for rank, idx in enumerate(ranked_indices[:2]):
            score = similarities[idx]
            # Color code matches (Green for high similarity, Yellow/Red for lower)
            if score > 0.5:
                border_color = "#2ecc71"  # Green
            elif score > 0.3:
                border_color = "#f1c40f"  # Yellow
            else:
                border_color = "#e74c3c"  # Red

            st.markdown(
                f'<div class="top-match-card" style="border: 2px solid {border_color}; padding: 15px; margin: 10px 0; border-radius: 8px; background-color: #f9f9f9; color: black;">'
                f'<span style="float: right; font-weight: bold; color: {border_color};">Score: {score:.4f} (Rank {rank+1})</span>'
                f'<strong>Chunk {idx + 1}:</strong><br/>'
                f'<p style="margin-top: 5px; font-style: italic;">"{chunks[idx]}"</p>'
                f'</div>',
                unsafe_allow_html=True
            )

        # --- STEP 5: DYNAMIC STRATEGY ANALYSIS DEEP DIVE ---
        st.write("---")
        st.subheader(f"📊 Strategy Breakdown: {strategy}")
        
        if strategy == "Fixed-size Character":
            st.markdown(
                """
                <div class="architecture-box">
                <h4>How it works:</h4>
                <p>Splits text by a strict number of characters or tokens (e.g., character 0 to 300, then 250 to 550 using overlap).</p>
                <hr style="margin: 10px 0; border-color: rgba(0,0,0,0.1);"/>
                <strong>👍 Pros:</strong> Extremely fast execution (O(1) time complexity) and simple to implement.<br/>
                <strong>👎 Cons:</strong> Breaks sentences and paragraphs mid-thought, shearing vital context boundaries.<br/>
                <strong>⚙️ Systems Scale Lens:</strong> Excellent choice for write-heavy, high-throughput pipelines where vector compute is a bottleneck, but yields the lowest retrieval accuracy for highly nuanced or technical search queries.
                </div>
                """,
                unsafe_allow_html=True
            )
        elif strategy == "Recursive (Sentence-based)":
            st.markdown(
                """
                <div class="architecture-box" style="border-left-color: #3182ce;">
                <h4>How it works:</h4>
                <p>Uses a nested list of logical separators (hierarchically checking paragraph breaks <code>\\n\\n</code>, line breaks <code>\\n</code>, punctuation marks <code>.</code>, and finally spaces) to keep sentences and concepts cohesive within chunk limits.</p>
                <hr style="margin: 10px 0; border-color: rgba(0,0,0,0.1);"/>
                <strong>👍 Pros:</strong> Greatly reduces semantic shearing without requiring machine learning models during ingestion.<br/>
                <strong>👎 Cons:</strong> Heavily dependent on clean, uniform document formatting (breaks on dirty datasets).<br/>
                <strong>⚙️ Systems Scale Lens:</strong> The baseline production standard for industry RAG pipelines. Offers an optimal balance between low CPU ingestion overhead and robust search results.
                </div>
                """,
                unsafe_allow_html=True
            )
        elif strategy == "Semantic Chunking":
            st.markdown(
                """
                <div class="architecture-box" style="border-left-color: #805ad5;">
                <h4>How it works:</h4>
                <p>Processes text sentence-by-sentence, runs them through an embedding model (like <code>all-MiniLM-L6-v2</code>), and monitors the cosine similarity of consecutive sentence vectors. When the difference falls below your threshold, a split is made.</p>
                <hr style="margin: 10px 0; border-color: rgba(0,0,0,0.1);"/>
                <strong>👍 Pros:</strong> Guarantees that complete, coherent topics are captured perfectly without overlapping boundaries.<br/>
                <strong>👎 Cons:</strong> Computationally expensive. Requires running model inference on every single sentence during ingestion.<br/>
                <strong>⚙️ Systems Scale Lens:</strong> Best for highly complex manuals and technical catalogs where search precision is the highest priority, and where ingestion pipelines are decoupled and scaled via async worker queues (e.g., Celery/RabbitMQ).
                </div>
                """,
                unsafe_allow_html=True
            )
else:
    st.info("Please enter text above to generate chunks before testing search.")