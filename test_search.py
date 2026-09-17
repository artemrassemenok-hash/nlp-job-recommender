from search import encode_text, find_jobs, get_job_details

my_text = "Python, SQL, машинное обучение, pandas, numpy"
vector = encode_text(my_text)

distances, indices = find_jobs(vector, top_n=5)
print("ID вакансий:", indices)
print("Расстояния:", distances)

jobs = get_job_details(indices)
print(jobs[['id', 'title', 'description']])