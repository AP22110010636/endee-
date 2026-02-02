
# Fandom  RAG Chatbot with Endee Vector Database + Gemini

A **Retrieval-Augmented Generation (RAG)** system that lets you ask questions about the Harry Potter and song of ice and fire  universe (mainly from the books). 

It uses:
- **Endee** — a high-performance, open-source vector database (https://github.com/EndeeLabs/endee)
- **sentence-transformers/all-MiniLM-L6-v2** embeddings
- **Google Gemini** (gemini-1.5-flash or similar) for answer generation
- Local vector index named `fandom_index` with ~109k vectors (dimension 384, cosine similarity)

## Features

- Chunking and embedding of Harry Potter text files
- Dense vector storage & similarity search using Endee (cosine, Float16, M=16)
- generate Id while inserting helps in easy retreival 
- Simple RAG prompt combining retrieved contexts + Gemini generation

Example questions that work well:
- "Why did Voldemort want to kill Harry Potter?"
- "What are the main characters in Harry Potter?"
- "Who killed Harry's parents?"

## Screenshots

### Endee Vector Index Overview (fandom_index – 108,944 vectors)


![Interface for endee](image.png)

### Endee Vector search by id View (example vector + metadata)

![search by id](image-1.png)


Shows source file, text chunk, norm, and vector values.
### Endee Indexes 

![alt text](image-2.png)

here i created fandom index , so it is showing fandom index 

## RAG Pipeline Diagram


Flow:  
Query → Embed → Retrieve from Endee → Build context → Prompt Gemini → Answer

## Setup & Installation

1. Clone repo & install dependencies

```bash
pip install -q langchain==0.1.16 faiss-cpu sentence-transformers pypdf \
  huggingface_hub transformers endee endee-langchain google-generativeai
```

2. Set Gemini API key

```python
import os
os.environ["GEMINI_API_KEY"] = "your-key-here"
```

3. Start your local **Endee** instance (default: http://localhost:32768 or your IP:32768)

Make sure `fandom_index` exists (or create one via UI / API).

4. Run the indexing code (only once — or when adding new books)

```python
# chunks generation 

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=100,
    length_function=len
)
chunks = splitter.split_documents(all_docs)
print(f"✅ Split documents into {len(chunks)} chunks")

from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS

# Create CPU-based embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'device': 'cpu'}
)

## using already created index 
from endee_langchain import EndeeVectorStore

vector_store = EndeeVectorStore(
    embedding=embeddings,
    endee_index=index
)

# adding chunks to index 
vector_store.add_texts(
    texts=[doc.page_content for doc in chunks],
    metadatas=[doc.metadata for doc in chunks]
)
```

Current index stats :
- Vectors: **108,944**
- Dimension: **384**
- Space: **cosine**
- Precision: **Float16**

## Usage

Run queries interactively:

```python
print(get_retriever_docs_with_scores("what are the main characters in harry potter"))
```

Example output snippet:

```
----
Content: Harry	Potter	characters,	names	and	related	indicia	are	trademarks	of	and	©	Warner	Bros.	Ent.
Harry	Potter	Publishing	Rights	©	J.K.	Rowling.
This	digital	edition	first	published	by	Pottermore	Limited	in	2015
Published	in	print	in	the	U.S.A.	by	Arthur	A.	Levine	Books,	an	imprint	of	Scholastic	Inc.
Metadata: {'source': './hp.txt'}
Score: 0.6406713128089905
----
Content: Text	copyright	©	2007	by	J.K.	Rowling.
Cover	illustration	by	Olly	Moss	©	Pottermore	Limited	2015
Interior	illustrations	by	Mary	GrandPré	©	2007	by	Warner	Bros.
Harry	Potter	characters,	names	and	related	indicia	are	trademarks	of	and	©	Warner	Bros.	Ent.
Harry	Potter	Publishing	Rights	©	J.K.	Rowling.
Metadata: {'source': './hp.txt'}
Score: 0.6237913370132446
```

Run queries interactively:

```python
print(rag_response("why voldemort want to kill harry potter"))
```

Example output snippet:

```
----
5     ##number of chunks retreived and below is answer
Ah, a grave question concerning that dark night, one which holds much significance. From what is known of that dreadful event, Lord Voldemort had a clear and immediate intent to kill young Harry Potter. He sought to eliminate the child after slaying James, Harry's father, and then Lily, who bravely shielded her son with her very life. Though the deeper currents of his dark ambition are often debated, his direct aim was to extinguish the boy's life. Yet, an ancient magic intervened, causing his own power to shatter when he could not harm Harry, as chronicled in the early lore of the wizarding world.
```

## Project Structure

```
├── hp.txt / fandom_*.txt      # raw book texts
├── contexts / d2 / fandom_*   # processed or notebooks
├── screenshots/               # UI captures (add yours)
├── main_rag.ipynb                # your full script
└── README.md
```

## Future Improvements

- Hybrid search (keyword + vector)
- Better chunking strategy (semantic splitter)
- Streamlit / Gradio UI
- Add more books / fanfics
- Evaluate retrieval quality (MRR, NDCG)

## Credits & References

- Harry Potter and song of ice and fire texts — public domain excerpts / your local copies (© J.K. Rowling)
- Endee vector DB → https://github.com/EndeeLabs/endee & https://endee.io
- Embeddings → sentence-transformers/all-MiniLM-L6-v2
- LLM → Google Gemini (gemini-1.5-flash)
# Endee Repository

This repository contains project files submitted as part of the Endee internship/hiring process.

## Contents
- Project files and documentation
- Implementation details and supporting resources

## Author
- Name: Appala Sai Sandeep
- University: SRM University AP

```
