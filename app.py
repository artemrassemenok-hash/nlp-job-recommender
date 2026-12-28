import streamlit as st
from search import encode_text, find_jobs, get_job_details, load_resumes

st.title("Рекомендация вакансий по резюме")
st.write("Введите текст резюме — система найдёт подходящие вакансии по смыслу.")

user_text = st.text_area("Введите текст резюме:", height=200)

resumes = load_resumes()
use_existing = st.checkbox("Или выбрать готовое резюме из датасета")

if use_existing:
    resume_id = st.selectbox("Выберите резюме", range(len(resumes)))
    user_text = str(resumes.iloc[resume_id].to_dict())

if st.button("Найти вакансии"):
    if not user_text:
        st.warning("Введите текст резюме или выберите готовое.")
    else:
        with st.spinner("Загружаю модель и ищу вакансии..."):
            vector = encode_text(user_text)
            distances, indices = find_jobs(vector, top_n=5)
            jobs = get_job_details(indices)

        st.success(f"Найдено {len(jobs)} вакансий")

        for i, (_, row) in enumerate(jobs.iterrows()):
            st.subheader(f"{i+1}. {row.get('title', 'Без названия')}")
            st.write(str(row.get('description', ''))[:300] + "...")
            st.write(f"**Похожесть:** {distances[0][i]:.2f}")
            st.markdown("---")
