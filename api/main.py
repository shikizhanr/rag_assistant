import os
import sys
import json
import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pipelines.ingestion import IngestionPipeline
from pipelines.retrieval import Retriever

app = FastAPI(title="DocMind RAG API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Инициализация компонентов RAG...")
ingestion_pipeline = IngestionPipeline()
retriever = Retriever()

# URL локального сервера Ollama по умолчанию
OLLAMA_URL = "http://localhost:11434/api/chat"
# Укажите ту модель, которую скачали
MODEL_NAME = "qwen2.5:7b-instruct" 

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Эндпоинт для загрузки и индексации документов."""
    os.makedirs("data", exist_ok=True)
    file_path = os.path.join("data", file.filename)
    
    try:
        with open(file_path, "wb") as f:
            f.write(await file.read())
            
        ingestion_pipeline.run(file_path)
        return {"status": "success", "message": f"Файл {file.filename} успешно проиндексирован."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при обработке файла: {str(e)}")

@app.get("/ask")
async def ask_question(query: str = Query(..., description="Ваш вопрос по документации")):
    """Эндпоинт для генерации ответа локальной LLM в реальном времени с точными цитатами."""
    
    context_chunks = retriever.search(query, top_k=5, final_top_k=2)
    
    if not context_chunks:
        async def empty_generator():
            yield "В базе данных не найдено релевантных документов для ответа."
        return StreamingResponse(empty_generator(), media_type="text/plain")

    context_text = ""
    for idx, chunk in enumerate(context_chunks):
        context_text += f"--- Фрагмент #{idx+1} (Источник: {chunk['source']}, Стр. {chunk['page']}) ---\n"
        context_text += f"{chunk['text']}\n\n"

    system_prompt = (
        "Ты — точный и честный корпоративный ассистент DocMind.\n"
        "Твоя задача — отвечать на вопросы пользователя строго на основе предоставленного ТЕКСТА ДОКУМЕНТОВ.\n"
        "ВНИМАНИЕ: Документы в тексте могут быть предоставлены на АНГЛИЙСКОМ языке, но твой ответ ВСЕГДА должен быть строго на РУССКОМ языке.\n"
        "Правила:\n"
        "1. Внимательно читай англоязычный контекст, переводи ключевые факты в уме и формулируй ответ на русском языке.\n"
        "2. Используй только факты из текста. Не придумывай ничего от себя и не используй внешние знания.\n"
        "3. Если в предоставленном тексте документов (неважно, на русском или английском) нет ответа на вопрос, честно ответь: 'В предоставленных документах нет информации об этом'.\n"
        "4. Пиши кратко, емко и по делу."
    )
    user_prompt = f"ТЕКСТ ДОКУМЕНТОВ:\n{context_text}\nВЫШЕ ОЗНАКОМЬСЯ С ДОКУМЕНТАМИ. Вопрос пользователя: {query}"

    sources_info = "\n\n**Использованные источники:**\n"
    for chunk in context_chunks:
        sources_info += f"- `{chunk['source']}` (Стр. {chunk['page']}) — Уверенность Cross-Encoder: {chunk['rerank_score']:.4f}\n"

    async def response_generator():
        yield "🤖 **Ответ DocMind:** "
        
        payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "stream": True,
            "options": {
                "temperature": 0.2
            }
        }

        try:
            async with httpx.AsyncClient() as client:
                async with client.stream("POST", OLLAMA_URL, json=payload, timeout=60.0) as response:
                    async for line in response.aiter_lines():
                        if line:
                            chunk_json = json.loads(line)
                            token = chunk_json.get("message", {}).get("content", "")
                            if token:
                                yield token
                                
            yield sources_info
            
        except Exception as e:
            yield f"\n[Ошибка локальной генерации: {str(e)}]"

    return StreamingResponse(response_generator(), media_type="text/plain")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)