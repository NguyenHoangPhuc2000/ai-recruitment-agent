from fastapi import FastAPI
import uvicorn

# Đoạn này sẽ TỰ ĐỘNG tạo ra đường dẫn /docs
app = FastAPI(title="AI Recruitment Agent")

@app.get("/")
def home():
    return {"status": "running"}

if __name__ == "__main__":
    # Lắng nghe ở port 8000 bên trong Docker
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)