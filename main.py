from fastapi import FastAPI

app = FastAPI(title='Enterprise AI Assistant')

@app.get("/")
def home():
    return {"Message":"Enterprise AI Assistant is running successfully 🚀"}
    
