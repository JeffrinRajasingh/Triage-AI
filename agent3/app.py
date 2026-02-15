# app.py
#!/usr/bin/env python3
"""
Hybrid Triage Doctor Assignment API
- Rules first (exact + fuzzy).
- Fallback to improved zero-shot (template ensemble + aliases).
Endpoints:
  POST /assign   -> {tag, disease, threshold} -> {assigned, scored, source}
  GET  /health
  GET  /labels[?tag=...]
"""

import os
from typing import Iterable, List, Tuple, Dict, Any, Optional

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from transformers import pipeline
from rapidfuzz import fuzz, process

# -----------------------------------------------------------------------------
# 1) Your RULES (kept exactly as you provided)
# -----------------------------------------------------------------------------
rules: Dict[str, Dict[str, Any]] = {
    "red": {
        "cardiac arrest": "Cardiologist",
        "myocardial infarction": "Cardiologist",
        "unstable angina": "Cardiologist",
        "severe arrhythmia": "Cardiologist",
        "ventricular fibrillation": "Cardiologist",
        "pulseless ventricular tachycardia": "Cardiologist",
        "asystole": "Cardiologist",
        "complete heart block": "Cardiologist",
        "massive pulmonary embolism": "Cardiologist",
        "cardiogenic shock": "Cardiologist",
        "ruptured aortic aneurysm": "Cardiothoracic Surgeon",
        "severe head injury": "Neurologist",
        "stroke": "Neurologist",
        "hemorrhagic stroke": "Neurologist",
        "ischemic stroke": "Neurologist",
        "subarachnoid hemorrhage": "Neurosurgeon",
        "epileptic seizure": "Neurologist",
        "status epilepticus": "Neurologist",
        "coma": "Neurologist",
        "traumatic brain injury": "Neurosurgeon",
        "spinal cord injury": "Neurosurgeon",
        "severe bleeding": "Trauma Surgeon",
        "polytrauma": "Trauma Surgeon",
        "gunshot wound": "Trauma Surgeon",
        "stab wound to chest": "Cardiothoracic Surgeon",
        "abdominal stab wound": "General Surgeon",
        "pelvic fracture with bleeding": "Orthopedic Surgeon",
        "open skull fracture": "Neurosurgeon",
        "crush injury": "Orthopedic Surgeon",
        "limb amputation": "Vascular Surgeon",
        "major burn": "Burn Specialist / Plastic Surgeon",
        "acute respiratory distress": "Pulmonologist",
        "severe asthma attack": "Pulmonologist",
        "copd exacerbation with hypoxia": "Pulmonologist",
        "respiratory failure": "Critical Care Specialist",
        "pulmonary edema": "Cardiologist",
        "tension pneumothorax": "Thoracic Surgeon",
        "massive hemothorax": "Thoracic Surgeon",
        "airway obstruction": "ENT Specialist",
        "cyanide poisoning": "Toxicologist",
        "organophosphate poisoning": "Toxicologist",
        "snake bite with shock": "Emergency Physician",
        "scorpion sting severe": "Emergency Physician",
        "drug overdose (opioid)": "Toxicologist",
        "alcohol poisoning": "Toxicologist",
        "carbon monoxide poisoning": "Pulmonologist",
        "septic shock": "Infectious Disease Specialist",
        "meningitis severe": "Neurologist",
        "encephalitis": "Neurologist",
        "necrotizing fasciitis": "General Surgeon",
        "dengue shock syndrome": "Infectious Disease Specialist",
        "malaria cerebral": "Infectious Disease Specialist",
        "ebola virus infection": "Infectious Disease Specialist",
        "covid-19 with ards": "Pulmonologist",
        "tuberculosis (tb)": "Pulmonologist",
        "hemorrhagic fevers": "Infectious Disease Specialist",
        "obstructed labor": "Gynecologist",
        "postpartum hemorrhage": "Gynecologist",
        "eclampsia": "Gynecologist",
        "uterine rupture": "Gynecologist",
        "severe neonatal sepsis": "Pediatrician",
        "newborn asphyxia": "Pediatrician",
        "premature baby critical": "Neonatologist",
        "anaphylactic shock": "Allergist / Emergency Physician",
        "heat stroke severe": "Emergency Physician",
        "hypothermia severe": "Emergency Physician",
        "massive trauma accident": "Trauma Surgeon",
        "electrocution": "Emergency Physician",
        "radiation poisoning": "Oncologist",
        "gas gangrene": "General Surgeon",
        "massive hemoptysis": "Pulmonologist",
        "liver failure acute": "Hepatologist",
        "renal failure acute": "Nephrologist",
        "diabetic ketoacidosis severe": "Endocrinologist",
        "thyroid storm": "Endocrinologist",
        "adrenal crisis": "Endocrinologist",
        "chronic kidney disease": "Nephrologist",
        "chronic obstructive pulmonary disease (copd)": "Pulmonologist",
    },
    "orange": {
        "unstable angina": "Cardiologist",
        "hypertensive urgency": "Cardiologist",
        "mild heart failure": "Cardiologist",
        "palpitations with dizziness": "Cardiologist",
        "moderate asthma attack": "Pulmonologist",
        "pneumonia with fever": "Pulmonologist",
        "bronchitis (severe)": "Pulmonologist",
        "emphysema flare-up": "Pulmonologist",
        "covid-19 (moderate)": "Pulmonologist",
        "concussion with brief loss of consciousness": "Neurologist",
        "moderate seizure (controlled)": "Neurologist",
        "vertigo with imbalance": "Neurologist",
        "suspected meningitis (stable)": "Neurologist",
        "neuropathy with weakness": "Neurologist",
        "fracture (arm/leg)": "Orthopedic",
        "hip fracture (stable)": "Orthopedic",
        "dislocated shoulder": "Orthopedic",
        "stable spinal fracture": "Orthopedic",
        "ligament tear": "Orthopedic",
        "appendicitis (non-ruptured)": "General Surgeon",
        "cholecystitis (gallbladder inflammation)": "Gastroenterologist",
        "gallstones with pain": "Gastroenterologist",
        "kidney stones (severe pain)": "Urologist",
        "pancreatitis (moderate)": "Gastroenterologist",
        "ulcer with bleeding (controlled)": "Gastroenterologist",
        "hepatitis with jaundice": "Hepatologist",
        "dengue fever (non-severe)": "Infectious Disease Specialist",
        "malaria (non-severe)": "Infectious Disease Specialist",
        "typhoid fever": "Infectious Disease Specialist",
        "severe influenza": "Infectious Disease Specialist",
        "hiv opportunistic infection": "Infectious Disease Specialist",
        "tuberculosis (active, stable)": "Pulmonologist",
        "deep cut (controlled bleeding)": "General Surgeon",
        "second-degree burns": "Plastic Surgeon",
        "third-degree burns (small area)": "Plastic Surgeon",
        "eye injury (trauma)": "Ophthalmologist",
        "ear drum rupture": "ENT Specialist",
        "jaw fracture (stable)": "Maxillofacial Surgeon",
        "ectopic pregnancy (stable)": "Gynecologist",
        "pelvic inflammatory disease": "Gynecologist",
        "miscarriage (incomplete)": "Gynecologist",
        "severe menstrual bleeding": "Gynecologist",
        "ovarian cyst rupture (stable)": "Gynecologist",
        "diabetic ketoacidosis (mild)": "Endocrinologist",
        "hyperthyroidism crisis (controlled)": "Endocrinologist",
        "adrenal insufficiency crisis (stable)": "Endocrinologist",
        "hypoglycemia (controlled)": "Endocrinologist",
        "anemia (severe)": "Hematologist",
        "hemophilia with bleeding (controlled)": "Hematologist",
        "sickle cell crisis (moderate)": "Hematologist",
        "thrombocytopenia with petechiae": "Hematologist",
        "severe allergic reaction (controlled)": "Allergist",
        "angioedema (airway stable)": "Allergist",
        "severe eczema flare": "Dermatologist",
        "autoimmune flare-up (e.g., lupus)": "Rheumatologist",
        "corneal ulcer": "Ophthalmologist",
        "acute glaucoma (stable vision)": "Ophthalmologist",
        "eye trauma (not penetrating)": "Ophthalmologist",
        "retinal detachment (stable)": "Ophthalmologist",
        "tonsillitis with airway obstruction (mild)": "ENT Specialist",
        "mastoiditis": "ENT Specialist",
        "sinus infection with fever": "ENT Specialist",
        "epistaxis (controlled)": "ENT Specialist",
        "cellulitis (spreading infection)": "Dermatologist",
        "psoriasis flare": "Dermatologist",
        "herpes zoster (shingles)": "Dermatologist",
        "scabies (severe)": "Dermatologist",
        "suicidal ideation (stable)": "Psychiatrist",
        "severe depression (urgent)": "Psychiatrist",
        "acute psychosis (non-violent)": "Psychiatrist",
        "manic episode (urgent)": "Psychiatrist",
        "moderate dehydration": "General Physician",
        "severe migraine": "Neurologist",
        "sepsis (stable blood pressure)": "Infectious Disease Specialist",
        "acute poisoning (stable airway)": "Toxicologist",
        "snake bite (stable)": "Toxicologist",
        "dog bite (non-severe)": "Infectious Disease Specialist",
    },
    "yellow": {
        "fever": "General Physician",
        "viral fever": "General Physician",
        "dengue (without warning signs)": "General Physician",
        "mild pneumonia": "Pulmonologist",
        "typhoid fever": "General Physician",
        "malaria (uncomplicated)": "Infectious Disease Specialist",
        "chickenpox": "General Physician",
        "measles": "General Physician",
        "mumps": "General Physician",
        "rubella": "General Physician",
        "bronchitis": "Pulmonologist",
        "mild asthma": "Pulmonologist",
        "allergic rhinitis": "ENT Specialist",
        "sinusitis": "ENT Specialist",
        "tonsillitis": "ENT Specialist",
        "mild covid-19 (no hypoxia)": "Pulmonologist",
        "stomach pain": "Gastroenterologist",
        "gastritis": "Gastroenterologist",
        "acid reflux (gerd)": "Gastroenterologist",
        "constipation": "Gastroenterologist",
        "irritable bowel syndrome (ibs)": "Gastroenterologist",
        "food poisoning (moderate dehydration)": "Gastroenterologist",
        "jaundice (stable)": "Hepatologist",
        "urinary tract infection (uti)": "Urologist",
        "kidney stones (small)": "Urologist",
        "bladder infection": "Urologist",
        "prostatitis": "Urologist",
        "migraine": "Neurologist",
        "epilepsy (controlled seizure)": "Neurologist",
        "tension headache": "Neurologist",
        "vertigo": "Neurologist",
        "parkinson's disease (stable)": "Neurologist",
        "diabetes (controlled)": "Endocrinologist",
        "hypothyroidism": "Endocrinologist",
        "hyperthyroidism": "Endocrinologist",
        "polycystic ovarian syndrome (pcos)": "Gynecologist",
        "vitamin d deficiency": "General Physician",
        "sprain": "Orthopedic",
        "ligament injury (partial tear)": "Orthopedic",
        "minor fracture (hairline)": "Orthopedic",
        "osteoarthritis (moderate)": "Orthopedic",
        "rheumatoid arthritis (controlled)": "Rheumatologist",
        "sciatica": "Orthopedic",
        "lower back pain": "Orthopedic",
        "eczema": "Dermatologist",
        "psoriasis": "Dermatologist",
        "acne": "Dermatologist",
        "fungal infection (ringworm)": "Dermatologist",
        "allergic skin rash": "Dermatologist",
        "scabies": "Dermatologist",
        "conjunctivitis": "Ophthalmologist",
        "glaucoma (controlled)": "Ophthalmologist",
        "cataract (early stage)": "Ophthalmologist",
        "ear infection (otitis media)": "ENT Specialist",
        "hearing loss (moderate)": "ENT Specialist",
        "stable angina": "Cardiologist",
        "palpitations (non-emergency)": "Cardiologist",
        "mild hypertension": "Cardiologist",
        "cholesterol (hyperlipidemia)": "Cardiologist",
        "menstrual irregularities": "Gynecologist",
        "endometriosis (moderate)": "Gynecologist",
        "pelvic inflammatory disease (pid)": "Gynecologist",
        "urinary incontinence": "Gynecologist",
        "fibroids (non-severe)": "Gynecologist",
        "ear infection (child)": "Pediatrician",
        "viral fever (child)": "Pediatrician",
        "mild malnutrition": "Pediatrician",
        "worm infection": "Pediatrician",
        "anxiety disorder": "Psychiatrist",
        "depression (moderate)": "Psychiatrist",
        "insomnia": "Psychiatrist",
        "ocd (controlled)": "Psychiatrist",
        "bipolar disorder (stable)": "Psychiatrist",
        "anemia (moderate)": "Hematologist",
        "sickle cell anemia (stable)": "Hematologist",
        "thalassemia (minor)": "Hematologist",
        "gout (moderate)": "Rheumatologist",
        "chronic fatigue syndrome": "General Physician",
        "autoimmune disorder (stable)": "Rheumatologist",
        "hepatitis b (chronic, stable)": "Hepatologist",
        "hiv (stable on art)": "Infectious Disease Specialist",
    },
    "green": {
        "common cold": "General Physician",
        "seasonal allergies": "Allergist / Immunologist",
        "mild headache": "General Physician",
        "seasonal flu (mild)": "General Physician",
        "fatigue (non-specific)": "General Physician",
        "mild dehydration": "General Physician",
        "mild asthma (well controlled)": "Pulmonologist",
        "allergic rhinitis": "ENT Specialist",
        "sinusitis (mild)": "ENT Specialist",
        "tonsillitis (mild)": "ENT Specialist",
        "bronchitis (mild)": "Pulmonologist",
        "mild covid-19 (home isolation)": "General Physician",
        "indigestion (dyspepsia)": "Gastroenterologist",
        "gastritis (mild)": "Gastroenterologist",
        "acid reflux (mild gerd)": "Gastroenterologist",
        "constipation": "Gastroenterologist",
        "irritable bowel syndrome (ibs)": "Gastroenterologist",
        "food intolerance (lactose, gluten)": "Gastroenterologist / Dietitian",
        "fatty liver (non-urgent)": "Hepatologist",
        "piles (non-bleeding, mild)": "Gastroenterologist",
        "urinary tract infection (mild)": "Urologist",
        "kidney stones (small, non-urgent)": "Urologist",
        "benign prostatic hyperplasia (bph)": "Urologist",
        "migraine (non-severe)": "Neurologist",
        "tension headache": "Neurologist",
        "insomnia": "Neurologist / Psychiatrist",
        "vertigo (occasional)": "Neurologist",
        "parkinson's disease (early stage)": "Neurologist",
        "diabetes (controlled)": "Endocrinologist",
        "hypothyroidism (stable)": "Endocrinologist",
        "hyperthyroidism (stable)": "Endocrinologist",
        "vitamin deficiency": "General Physician",
        "obesity (non-urgent)": "Dietitian / Endocrinologist",
        "polycystic ovarian syndrome (pcos)": "Gynecologist / Endocrinologist",
        "mild back pain": "Orthopedic / Physiotherapist",
        "low back strain": "Physiotherapist",
        "sprain (non-severe)": "Orthopedic",
        "minor injuries (cuts, bruises)": "General Physician",
        "osteoarthritis (early stage)": "Orthopedic",
        "rheumatoid arthritis (stable)": "Rheumatologist",
        "osteoporosis (non-urgent)": "Orthopedic / Endocrinologist",
        "acne (mild)": "Dermatologist",
        "dandruff": "Dermatologist",
        "hair fall": "Dermatologist / Trichologist",
        "eczema (mild)": "Dermatologist",
        "psoriasis (mild)": "Dermatologist",
        "fungal skin infection": "Dermatologist",
        "allergic skin rash": "Dermatologist",
        "vitiligo": "Dermatologist",
        "alopecia areata (mild)": "Dermatologist",
        "conjunctivitis (mild)": "Ophthalmologist",
        "dry eyes": "Ophthalmologist",
        "early cataract (non-urgent)": "Ophthalmologist",
        "hearing loss (non-severe)": "ENT Specialist",
        "chronic sinusitis (non-urgent)": "ENT Specialist",
        "mild hypertension (controlled)": "Cardiologist",
        "palpitations (non-urgent)": "Cardiologist",
        "cholesterol (hyperlipidemia, stable)": "Cardiologist",
        "menstrual irregularities": "Gynecologist",
        "pcos (stable)": "Gynecologist",
        "pregnancy (routine checkup)": "Gynecologist",
        "fibroids (small, non-severe)": "Gynecologist",
        "mild viral fever (child)": "Pediatrician",
        "ear infection (mild, child)": "Pediatrician",
        "speech delay (child)": "Pediatrician / Speech Therapist",
        "mild malnutrition (child)": "Pediatrician",
        "anxiety disorder (mild)": "Psychiatrist",
        "depression (mild)": "Psychiatrist",
        "ocd (stable)": "Psychiatrist",
        "adhd (mild)": "Psychiatrist / Pediatric Neurologist",
        "anemia (mild)": "Hematologist",
        "gout (mild)": "Rheumatologist",
        "autoimmune disorder (stable)": "Rheumatologist",
        "hemorrhoids (non-urgent)": "Gastroenterologist",
        "fibromyalgia": "Rheumatologist",
        "chronic fatigue syndrome": "General Physician",
        "post-surgical follow-up (stable)": "Surgeon",
    },
    "black": {},
}

# -----------------------------------------------------------------------------
# 2) Label utils
# -----------------------------------------------------------------------------
CANON_LABELS: List[str] = [
    "Emergency Physician", "Emergency medicine", "General Physician", "Cardiologist",
    "Pulmonologist", "Neurologist", "Pediatrician", "General Surgeon",
    "Orthopedic", "Orthopedic Surgeon", "Gynecologist", "ENT Specialist",
    "Gastroenterologist", "Hepatologist", "Urologist", "Dermatologist",
    "Psychiatrist", "Endocrinologist", "Hematologist", "Neurosurgeon",
    "Cardiothoracic Surgeon", "Vascular Surgeon", "Plastic Surgeon",
    "Maxillofacial Surgeon", "Ophthalmologist", "Dietitian", "Trichologist",
    "Physiotherapist", "Rheumatologist", "Toxicologist", "Oncologist",
    "Critical Care Specialist", "Neonatologist", "Burn Specialist / Plastic Surgeon",
    "Thoracic Surgeon", "Infectious Disease Specialist", "Surgeon",
    "Pediatric Neurologist", "Speech Therapist",
]

LABEL_ALIASES: Dict[str, List[str]] = {
    "General Physician": ["GP", "general medicine", "physician", "internal medicine"],
    "Emergency medicine": ["emergency", "ER doctor", "A&E", "casualty doctor"],
    "Emergency Physician": ["ER physician", "emergency doctor"],
    "Orthopedic": ["orthopedics", "ortho", "bone specialist"],
    "ENT Specialist": ["otolaryngologist", "ear nose throat", "ENT"],
    "Cardiothoracic Surgeon": ["CT surgery", "heart surgeon"],
    "Gastroenterologist": ["GI physician", "gastro"],
    "Pulmonologist": ["chest physician", "respiratory physician"],
}

DEFAULT_SPECIALTIES: List[str] = CANON_LABELS[:]

def _unique_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in items:
        if not x:
            continue
        s = str(x).strip()
        if not s:
            continue
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out

def _flatten_specialties_from_rules(rules_obj: Dict[str, Dict[str, Any]]) -> List[str]:
    acc: List[str] = []
    for disease_map in (rules_obj or {}).values():
        if not isinstance(disease_map, dict):
            continue
        for _d, spec in disease_map.items():
            if spec is None:
                continue
            if isinstance(spec, (list, tuple, set)):
                acc.extend(map(str, spec))
            else:
                acc.append(str(spec))
    return _unique_keep_order(acc)

def _per_tag_specialties(rules_obj: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for tag, disease_map in (rules_obj or {}).items():
        if not isinstance(disease_map, dict):
            continue
        bag: List[str] = []
        for _d, spec in disease_map.items():
            if spec is None:
                continue
            if isinstance(spec, (list, tuple, set)):
                bag.extend(map(str, spec))
            else:
                bag.append(str(spec))
        out[str(tag).lower()] = _unique_keep_order(bag)
    return out

ALL_SPECIALTIES: List[str] = _flatten_specialties_from_rules(rules) or DEFAULT_SPECIALTIES[:]
SPECIALTIES_BY_TAG: Dict[str, List[str]] = _per_tag_specialties(rules)
for k, v in list(SPECIALTIES_BY_TAG.items()):
    if not v:
        SPECIALTIES_BY_TAG[k] = ALL_SPECIALTIES[:]

# -----------------------------------------------------------------------------
# 3) Rules-first matcher (exact + fuzzy)
# -----------------------------------------------------------------------------
def _normalize_text(s: str) -> str:
    return " ".join((s or "").lower().strip().split())

def _rules_lookup(tag: str, disease: str) -> Optional[str]:
    if not disease:
        return None
    d_norm = _normalize_text(disease)

    # prefer same-tag matches
    tag_map = rules.get(tag) or rules.get(tag.capitalize()) or rules.get(tag.upper())
    if isinstance(tag_map, dict):
        # exact
        if d_norm in (_normalize_text(k) for k in tag_map.keys()):
            for k, v in tag_map.items():
                if _normalize_text(k) == d_norm:
                    return v if isinstance(v, str) else (v[0] if v else None)
        # fuzzy
        choices = list(tag_map.keys())
        best = process.extractOne(d_norm, choices, scorer=fuzz.token_set_ratio)
        if best and best[1] >= 88:
            v = tag_map[best[0]]
            return v if isinstance(v, str) else (v[0] if v else None)

    # any-tag exact
    for disease_map in rules.values():
        if not isinstance(disease_map, dict):
            continue
        for k, v in disease_map.items():
            if _normalize_text(k) == d_norm:
                return v if isinstance(v, str) else (v[0] if v else None)

    # any-tag fuzzy
    all_keys = []
    for disease_map in rules.values():
        if isinstance(disease_map, dict):
            all_keys.extend(disease_map.keys())
    if all_keys:
        best = process.extractOne(d_norm, all_keys, scorer=fuzz.token_set_ratio)
        if best and best[1] >= 86:
            for disease_map in rules.values():
                if isinstance(disease_map, dict) and best[0] in disease_map:
                    v = disease_map[best[0]]
                    return v if isinstance(v, str) else (v[0] if v else None)

    return None

# -----------------------------------------------------------------------------
# 4) Zero-shot with template ensemble + aliases
# -----------------------------------------------------------------------------
_CLF = None

def get_model():
    global _CLF
    if _CLF is None:
        model_name = os.getenv("ZSL_MODEL", "facebook/bart-large-mnli")
        device_env = os.getenv("ZSL_DEVICE", "").strip().lower()
        device = 0 if device_env in ("cuda", "cuda:0", "0") else -1
        _CLF = pipeline("zero-shot-classification", model=model_name, device=device)
    return _CLF

TEMPLATES = [
    "This condition should be treated by a {}.",
    "The best specialist to manage this patient is a {}.",
    "This patient needs a {}.",
]

def _expand_with_aliases(labels: List[str]) -> Tuple[List[str], Dict[str, str]]:
    expanded: List[str] = []
    back: Dict[str, str] = {}
    for canon in labels:
        expanded.append(canon)
        back[canon] = canon
        for alias in LABEL_ALIASES.get(canon, []):
            expanded.append(alias)
            back[alias] = canon
    return _unique_keep_order(expanded), back

def zero_shot_assign(tag: str, disease: str) -> Tuple[str, List[Tuple[str, float]]]:
    tag_lower = (tag or "").strip().lower()
    disease = (disease or "").strip()
    if not disease:
        return "Doctor not found (empty condition given).", []

    per_tag = SPECIALTIES_BY_TAG.get(tag_lower) or ALL_SPECIALTIES
    # Keep non-canonical labels too (hospital-specific names are fine)
    canon = _unique_keep_order([lbl for lbl in per_tag]) or CANON_LABELS[:]

    expanded, inv = _expand_with_aliases(canon)
    clf = get_model()

    agg: Dict[str, float] = {c: 0.0 for c in canon}
    for tpl in TEMPLATES:
        out = clf(
            sequences=disease,
            candidate_labels=expanded,
            hypothesis_template=tpl,
            multi_label=False,
        )
        for lab, sc in zip(out.get("labels", []), out.get("scores", [])):
            agg[inv.get(lab, lab)] = agg.get(inv.get(lab, lab), 0.0) + float(sc)

    n = max(1, len(TEMPLATES))
    ranked = sorted(((k, v / n) for k, v in agg.items()), key=lambda x: x[1], reverse=True)
    if not ranked:
        return "Doctor not found (model returned no labels).", []
    return ranked[0][0], ranked

# -----------------------------------------------------------------------------
# 5) Public API (hybrid logic)
# -----------------------------------------------------------------------------
def assign_doctor_hybrid(input_tag: str, input_disease: str, threshold: float = 0.35) -> Tuple[str, List[Tuple[str, float]], str]:
    """
    Returns:
      assigned: str
      scored:   [(label, score)]
      source:   "rules" | "zero-shot"
    """
    tag = (input_tag or "").strip().lower()
    disease = (input_disease or "").strip()

    if tag == "black":
        return "No doctor assigned (handled by mortuary unit).", [], "rules"

    # 1) Rules first
    from_rules = _rules_lookup(tag, disease)
    if isinstance(from_rules, str) and from_rules.strip():
        return from_rules.strip(), [], "rules"

    # 2) Zero-shot fallback
    top, ranked = zero_shot_assign(tag, disease)
    if ranked and ranked[0][1] >= threshold:
        return top, ranked, "zero-shot"
    if ranked:
        return "Doctor not found for given tag and disease.", ranked, "zero-shot"
    return "Doctor not found (model returned no labels).", [], "zero-shot"

# -----------------------------------------------------------------------------
# 6) FastAPI app + schemas
# -----------------------------------------------------------------------------
app = FastAPI(title="Triage Doctor Assignment API (Hybrid)", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_origin_regex=".*",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AssignRequest(BaseModel):
    tag: str = Field(..., description="Triage tag (Red/Orange/Yellow/Green/Black)")
    disease: str = Field(..., description="Condition or diagnosis text")
    threshold: float = Field(0.35, ge=0.0, le=0.99, description="Min probability to accept top label")

class AssignResponse(BaseModel):
    assigned: str
    scored: List[Tuple[str, float]]
    source: str  # "rules" | "zero-shot"

@app.post("/assign", response_model=AssignResponse)
def assign(req: AssignRequest):
    assigned, scored, source = assign_doctor_hybrid(req.tag, req.disease, req.threshold)
    return {"assigned": assigned, "scored": scored[:10], "source": source}

@app.get("/health")
def health():
    return {
        "ok": True,
        "all_specialties_count": len(ALL_SPECIALTIES),
        "tags": sorted(SPECIALTIES_BY_TAG.keys()),
        "model_ready": _CLF is not None,
    }

@app.get("/labels")
def labels(tag: Optional[str] = None):
    if tag:
        tag_lower = tag.strip().lower()
        labels = SPECIALTIES_BY_TAG.get(tag_lower, [])
        return {
            "tag": tag,
            "labels": labels,
            "fallback_to_all": (not bool(SPECIALTIES_BY_TAG.get(tag_lower)) and bool(ALL_SPECIALTIES)),
        }
    return {"all": ALL_SPECIALTIES, "by_tag": SPECIALTIES_BY_TAG}

# -----------------------------------------------------------------------------
# 7) Entrypoint
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # Run: python app.py
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)