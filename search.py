import os
import pandas as pd
import numpy as np
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer

DEMO_JOBS = [
    {"id": 1, "title": "Python Backend Developer (FastAPI / Django)", "description": "Разработка высоконагруженных REST API на Python, FastAPI, PostgreSQL, Docker, Redis. Оптимизация SQL-запросов, интеграция внешних сервисов и микросервисов."},
    {"id": 2, "title": "NLP / Machine Learning Engineer", "description": "Разработка моделей обработки естественного языка, семантический поиск, векторные базы данных FAISS, Transformers, PyTorch, эмбеддинги, RAG-системы и LLM."},
    {"id": 3, "title": "Data Analyst / Продуктовый аналитик", "description": "Анализ продуктовых метрик, воронок конверсии, проведение A/B-тестов, SQL, Python (Pandas, NumPy), построение интерактивных дашбордов и отчётов для бизнеса."},
    {"id": 4, "title": "AI / LLM Prompt Engineer & Bot Developer", "description": "Создание умных Telegram-ботов, интеграция LLM API, автоматизация бизнес-процессов, Google Apps Script, проектирование промптов и сценариев диалогов."},
    {"id": 5, "title": "Data Scientist (Рекомендательные системы)", "description": "Построение рекомендательных алгоритмов, ранжирование, работа с текстовыми и табличными данными, Scikit-learn, CatBoost, PyTorch, оценка качества моделей."},
    {"id": 6, "title": "Frontend Developer (React / TypeScript)", "description": "Разработка современных веб-интерфейсов, SPA на React, TypeScript, HTML5, CSS3, адаптивная вёрстка, интеграция с REST API и оптимизация скорости загрузки."},
    {"id": 7, "title": "Project Manager в IT / AI-проекты", "description": "Управление IT-проектами, постановка задач команде разработки, контроль сроков и метрик, коммуникация с заказчиками, ведение бэклога и документации."},
    {"id": 8, "title": "QA Automation Engineer (Python)", "description": "Автоматизация тестирования веб-приложений и API на Python, Pytest, Selenium, написание тест-кейсов, интеграция автотестов в CI/CD пайплайны."},
    {"id": 9, "title": "DevOps / MLOps Engineer", "description": "Настройка CI/CD, контейнеризация Docker, Kubernetes, деплой ML-моделей в продакшен, мониторинг серверов Linux, автоматизация инфраструктуры."},
    {"id": 10, "title": "Бизнес-аналитик / Системный аналитик", "description": "Сбор и формализация бизнес-требований, проектирование процессов, написание ТЗ, анализ эффективности отделов продаж и автоматизация отчётности."}
]

DEMO_RESUMES = [
    {"title": "Python / NLP разработчик", "skills": "Python, PyTorch, Sentence-Transformers, FAISS, Streamlit, SQL, Git, разработка рекомендательных систем и семантического поиска по текстам."},
    {"title": "Аналитик данных / AI-интегратор", "skills": "Анализ воронок продаж, Python, Pandas, SQL, создание интерактивных дашбордов, разработка Telegram-ботов и автоматизация Google Таблиц."},
    {"title": "Backend / Fullstack разработчик", "skills": "Python, FastAPI, REST API, HTML, CSS, JavaScript, Docker, работа с базами данных и деплой веб-приложений."}
]


@st.cache_resource
def load_model():
    return SentenceTransformer('cointegrated/rubert-tiny2')


@st.cache_resource
def load_index_and_data():
    if os.path.exists('data/postings.index') and os.path.exists('data/postings.csv'):
        return faiss.read_index('data/postings.index'), None

    df = pd.DataFrame(DEMO_JOBS)
    model = load_model()
    texts = (df['title'] + '. ' + df['description']).tolist()
    embeddings = model.encode(texts)
    embeddings = np.array(embeddings, dtype='float32')
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index, df


@st.cache_data
def load_resumes():
    if os.path.exists('data/resumes.csv'):
        return pd.read_csv('data/resumes.csv')
    return pd.DataFrame(DEMO_RESUMES)


def encode_text(text):
    model = load_model()
    vector = model.encode(text)
    vector = np.array(vector, dtype='float32').reshape(1, -1)
    faiss.normalize_L2(vector)
    return vector


def find_jobs(vector, top_n=5):
    index, _ = load_index_and_data()
    k = min(top_n, index.ntotal)
    distances, indices = index.search(vector, k)
    return distances, indices


def get_job_details(indices, chunk_size=10000):
    _, demo_df = load_index_and_data()
    if demo_df is not None:
        return demo_df.iloc[indices[0]]

    target_ids = set(indices[0].tolist())
    found = []
    for chunk in pd.read_csv('data/postings.csv', chunksize=chunk_size):
        matches = chunk[chunk['id'].isin(target_ids)]
        found.append(matches)
    return pd.concat(found)
