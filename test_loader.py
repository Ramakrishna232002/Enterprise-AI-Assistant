from app.ingestion.document_loader import load_pdf

text = load_pdf("data/raw/ram.pdf")

print(text[:500])