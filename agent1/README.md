\
# MedAssist OCR Intake (Step 1)

This service ingests **PDFs or images** of medical reports and returns OCR output as JSON.
Two engines are available:

- **Tesseract** (default): quick baseline for printed text.
- **Advanced**: **CRAFT** (text detection) + **TrOCR** (recognition).
- **Handwritten**: Advanced with `microsoft/trocr-base-handwritten` for prescriptions.

## Quick Start

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Ensure Tesseract binary is installed; if not on PATH, set in .env:
# TESSERACT_CMD=/usr/bin/tesseract
python app.py
```

Test:
```bash
curl -F "file=@sample.pdf" "http://localhost:8000/intake/report"          # tesseract
curl -F "file=@sample.pdf" "http://localhost:8000/intake/report?engine=advanced&device=cpu"
curl -F "file=@rx.jpg"    "http://localhost:8000/intake/report?engine=handwritten&device=cpu"
```

## Advanced Engine Setup (CRAFT + TrOCR)

1. **Clone CRAFT-pytorch** and set env:
   ```bash
   git clone https://github.com/clovaai/CRAFT-pytorch
   export CRAFT_REPO_PATH=/absolute/path/to/CRAFT-pytorch
   ```
2. **Download CRAFT weights** (e.g., `craft_mlt_25k.pth`) and set:
   ```bash
   export CRAFT_WEIGHTS_PATH=/absolute/path/to/craft_mlt_25k.pth
   ```
3. (Sometimes required) Edit `basenet/vgg16_bn.py` per repo issues to remove deprecated imports.

4. **Run** with the advanced engine:
   ```bash
   curl -F "file=@sample.pdf" "http://localhost:8000/intake/report?engine=advanced&device=cuda"
   ```

### Environment variables (optional)
- `TESSERACT_CMD` — path to Tesseract binary
- `CRAFT_REPO_PATH` — path to cloned CRAFT-pytorch repo
- `CRAFT_WEIGHTS_PATH` — path to CRAFT weights `.pth`
- `OCR_DEVICE` — default device for advanced engine (`cpu`/`cuda`)
- `TROCR_PRINTED_MODEL` — Hugging Face id for printed model (default: `microsoft/trocr-base-printed`)
- `TROCR_HAND_MODEL` — Hugging Face id for handwriting (default: `microsoft/trocr-base-handwritten`)

## Output Schema
```json
{
  "pages": [
    {
      "text": "full text ...",
      "blocks": [
        {"bbox":[x,y,w,h], "text":"...", "conf": null}
      ]
    }
  ],
  "meta": {"engine":"...", "device":"..."}
}
```

> Note: TrOCR doesn't provide a native confidence score; `conf` is `null` for advanced engine.
> For production, add a language model spell-check or medical lexicon post-processing step.
