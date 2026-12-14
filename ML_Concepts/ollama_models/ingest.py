from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import CSVLoader
from tqdm import tqdm
from embeddings import get_embedding_model

CSV_PATH = r"E:\Study\Machine-Learning\ML_Concepts\london_merged.csv"
DB_PATH = "./chroma_db"
COLLECTION_NAME = "london_weather"


BATCH_SIZE = 100

# Initialize embedding model
hf = get_embedding_model()

# 2. Load CSV
loader = CSVLoader(
    file_path=CSV_PATH,
    csv_args={"delimiter": ","}
)

documents = loader.load()
print(f"Loaded {len(documents)} documents")

# 3. Split documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")

# 4. Create Chroma vector store
vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=hf,
    persist_directory=DB_PATH
)

# Prevent accidental duplicate ingestion
if vectorstore._collection.count() > 0:
    print("Collection already contains documents.")
    print("Existing records:", vectorstore._collection.count())
    print("Skipping ingestion.")
    exit()

# Ingest in batches
for i in tqdm(
    range(0, len(chunks), BATCH_SIZE),
    desc="Ingesting chunks"
):
    batch = chunks[i:i + BATCH_SIZE]
    vectorstore.add_documents(batch)

print("Ingestion completed!")
print("Total records:", vectorstore._collection.count())







