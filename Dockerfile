FROM python:3.12-slim
WORKDIR /app

COPY requirements.txt .
# Install the CPU version of torch, which is much smaller
RUN pip install --no-cache-dir "$(grep -i '^torch==' requirements.txt | tr -d '\r')" --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt
# Download the embedding model while building
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY app ./app
COPY frontend ./frontend