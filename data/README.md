# Evaluation Dataset Directory

- `eval_pairs.json`: Already populated with 36 anonymised synthetic `(resume_md, jd_text)` pairs (12 profiles × 3 JDs).
- `resumes/`: Place 10–20 consented real resumes (`.pdf`, `.md`, or `.txt`) here to build a real-resume dataset.
- `jds/`: Place public job descriptions (`.txt` or `.md`, at least 3 files) here to pair with the resumes in `resumes/`.

Once populated, run:
```powershell
.venv\Scripts\python.exe scripts\build_dataset.py --resumes-dir data\resumes --jds-dir data\jds --output data\eval_pairs.json
```
