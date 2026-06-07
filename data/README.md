# Data

This folder holds the source document used by the RAG pipeline.

## Required file

```
data/medical_diagnosis_manual.pdf
```

The notebook expects a medical reference PDF (e.g., a Merck/medical diagnosis manual, 4,000+ pages) at this path.

## Why it is not in the repository

- **Size:** the PDF is ~20 MB, which is large for a Git repository.
- **Licensing:** the manual is the property of its respective copyright holders and is not redistributed here.

The file is excluded via [`.gitignore`](../.gitignore). Add your own copy locally before running the notebook.

## Using a different document

The pipeline is document-agnostic. To use another PDF, drop it in this folder and update the `pdf_path` variable in the notebook accordingly.
