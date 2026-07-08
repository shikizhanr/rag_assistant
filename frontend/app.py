import streamlit as st
import requests

st.set_page_config(page_title="DocMind — Личный RAG-Ассистент", page_icon="🤖", layout="centered")

BACKEND_URL = "http://localhost:8000"

st.title("🤖 DocMind")
st.caption("🚀 RAG-сервис: умный поиск по вашей личной документации с точными цитатами")

# --- БОКОВАЯ ПАНЕЛЬ ДЛЯ ЗАГРУЗКИ ФАЙЛОВ ---
with st.sidebar:
    st.header("📁 Загрузка документов")
    uploaded_file = st.file_uploader(
        "Выберите файл (PDF, MD, TXT)", 
        type=["pdf", "txt", "md"], 
        help="Файл будет автоматически распарсен, нарезан на чанки и сохранен в Qdrant"
    )
    
    if uploaded_file is not None:
        # Кнопка для отправки файла на бэкенд
        if st.button("Проиндексировать документ", use_container_width=True):
            with st.spinner("Обработка файла и генерация эмбеддингов..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    response = requests.post(f"{BACKEND_URL}/upload", files=files)
                    
                    if response.status_code == 200:
                        st.success(f"✅ {uploaded_file.name} успешно добавлен в базу!")
                    else:
                        st.error(f"❌ Ошибка бэкенда: {response.json().get('detail', 'Неизвестная ошибка')}")
                except Exception as e:
                    st.error(f"❌ Не удалось связаться с сервером: {e}")

# --- ИНИЦИАЛИЗАЦИЯ ИСТОРИИ ЧАТА ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Отображаем все предыдущие сообщения из истории при перезапуске страницы
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- ОКНО ВВОДА ЗАПРОСА ---
if user_query := st.chat_input("Задайте вопрос по вашим документам..."):
    
    with st.chat_message("user"):
        st.markdown(user_query)
        
    st.session_state.messages.append({"role": "user", "content": user_query})

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        
        try:
            with requests.get(f"{BACKEND_URL}/ask", params={"query": user_query}, stream=True) as r:
                if r.status_code == 200:
                    for chunk in r.iter_content(chunk_size=None, decode_unicode=True):
                        if chunk:
                            full_response += chunk
                            response_placeholder.markdown(full_response)
                else:
                    full_response = "❌ Произошла ошибка на стороне сервера генерации."
                    response_placeholder.markdown(full_response)
        except Exception as e:
            full_response = f"❌ Ошибка подключения к бэкенду: {e}"
            response_placeholder.markdown(full_response)
            
        st.session_state.messages.append({"role": "assistant", "content": full_response})