import pandas as pd
import numpy as np
import json
import faiss
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

resumes = pd.read_csv('data/resumes.csv')
index = faiss.read_index('data/postings.index')


def encode_text(text):
    vector = model.encode(text)
    vector = np.array(vector, dtype='float32').reshape(1, -1)
    faiss.normalize_L2(vector)
    return vector


def find_jobs(vector, top_n=5):
    distances, indices = index.search(vector, top_n)
    return distances, indices


def get_job_details(indices, chunk_size=10000):
    target_ids = set(indices[0].tolist())
    found = []
    
    for chunk in pd.read_csv('data/postings.csv', chunksize=chunk_size):
        matches = chunk[chunk['id'].isin(target_ids)]
        found.append(matches)
    
    return pd.concat(found)