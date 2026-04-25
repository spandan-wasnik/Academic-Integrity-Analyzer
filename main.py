"""
Academic Integrity Analyzer — FastAPI Backend
Main API server with /analyze endpoint.
"""

import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from backend.extractor import pdf_to_clean_text, purify_text
from backend.chunker import chunk_text
from backend.stylometry import extract_features_batch
from backend.analyzer import full_analysis
from backend.citation_analysis import extract_reference_metadata, analyze_citations_in_chunks
from backend.semantic_search import trace_sources_for_suspicious_chunks

app = FastAPI(
    title="Academic Integrity Analyzer",
    description="Detect invisible plagiarism through stylometric analysis",
    version="1.0.0",
)

# ── CORS ──
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Serve frontend static files ──
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
async def serve_frontend():
    """Serve the main frontend page."""
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Academic Integrity Analyzer API is running. POST a PDF to /analyze"}


@app.post("/analyze")
async def analyze_document(file: UploadFile = File(...)):
    """
    Analyze an uploaded PDF for writing style, author count, and citation consistency.
    """
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        pdf_bytes = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading file: {str(e)}")

    if len(pdf_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    # ── Pipeline ──
    try:
        # Step 1: Extract and clean structural text (keeps [1] style citations)
        extract_result = pdf_to_clean_text(pdf_bytes)
        structural_text = extract_result["structural"]
        raw_text = extract_result["raw"]

        if len(structural_text.split()) < 50:
            raise HTTPException(
                status_code=400,
                detail="Document has too little text for meaningful analysis."
            )

        # Step 2: Extract Reference Metadata (from raw text)
        ref_metadata = extract_reference_metadata(raw_text)

        # Step 3: Chunk the structural text (we need the citations in the chunks)
        structural_chunks = chunk_text(structural_text)

        # Step 4: Run Citation Forensics
        citation_report = analyze_citations_in_chunks(
            [c["text"] for c in structural_chunks], 
            ref_metadata
        )

        # Step 5: Purify chunks for Stylometry (remove [1] tags now)
        for chunk in structural_chunks:
            chunk["text"] = purify_text(chunk["text"])

        # Step 6: Extract stylometric features
        chunks_with_features = extract_features_batch(structural_chunks)

        # Step 7: Run full analysis (now includes clustering and citation data)
        results = full_analysis(chunks_with_features, citation_report)

        # Step 8: Semantic Source Tracing (arXiv search)
        # We perform semantic search on suspicious sections to find probable sources
        if results["suspicious_sections"]:
            semantic_sources = trace_sources_for_suspicious_chunks(
                results["suspicious_sections"], 
                results["chunks"]
            )
            results["semantic_sources"] = semantic_sources
        else:
            results["semantic_sources"] = []

        # Add metadata
        results["filename"] = file.filename
        results["total_words"] = len(structural_text.split())

        return results

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "Academic Integrity Analyzer"}

from backend.reporter import generate_text_report, generate_pdf_report
from fastapi.responses import Response

@app.post("/report")
async def get_report(data: dict, format: str = "txt"):
    """
    Generate and download a forensic report in PDF or Text format.
    """
    if format == "pdf":
        report_bytes = generate_pdf_report(data)
        media_type = "application/pdf"
        ext = "pdf"
    else:
        report_text = generate_text_report(data)
        report_bytes = report_text.encode("utf-8")
        media_type = "text/plain"
        ext = "txt"
        
    filename = f"Forensic_Report_{data.get('filename', 'document')}.{ext}"
    return Response(
        content=report_bytes,
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
