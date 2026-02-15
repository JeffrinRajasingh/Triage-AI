import streamlit as st

# Rules for triage
rules = {
     "red": {
            # 🫀 Cardiac / Heart Emergencies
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

            # 🧠 Neurological Emergencies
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

            # 🩸 Severe Trauma / Surgical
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

            # 🫁 Respiratory
            "acute respiratory distress": "Pulmonologist",
            "severe asthma attack": "Pulmonologist",
            "copd exacerbation with hypoxia": "Pulmonologist",
            "respiratory failure": "Critical Care Specialist",
            "pulmonary edema": "Cardiologist",
            "tension pneumothorax": "Thoracic Surgeon",
            "massive hemothorax": "Thoracic Surgeon",
            "airway obstruction": "ENT Specialist",

            # 🧪 Toxicology & Poisoning
            "cyanide poisoning": "Toxicologist",
            "organophosphate poisoning": "Toxicologist",
            "snake bite with shock": "Emergency Physician",
            "scorpion sting severe": "Emergency Physician",
            "drug overdose (opioid)": "Toxicologist",
            "alcohol poisoning": "Toxicologist",
            "carbon monoxide poisoning": "Pulmonologist",

            # 🧬 Infectious Diseases (Critical)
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

            # 👶 Obstetric / Pediatric Emergencies
            "obstructed labor": "Gynecologist",
            "postpartum hemorrhage": "Gynecologist",
            "eclampsia": "Gynecologist",
            "uterine rupture": "Gynecologist",
            "severe neonatal sepsis": "Pediatrician",
            "newborn asphyxia": "Pediatrician",
            "premature baby critical": "Neonatologist",

            # 🧵 Others (Severe Rare / Real Cases)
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

            # Newly added from your request
            "chronic kidney disease": "Nephrologist",
            "chronic obstructive pulmonary disease (copd)": "Pulmonologist"
        },
    "orange": {
            # 🫀 Cardiac (urgent but not full arrest)
            "unstable angina": "Cardiologist",
            "hypertensive urgency": "Cardiologist",
            "mild heart failure": "Cardiologist",
            "palpitations with dizziness": "Cardiologist",

            # 🫁 Respiratory
            "moderate asthma attack": "Pulmonologist",
            "pneumonia with fever": "Pulmonologist",
            "bronchitis (severe)": "Pulmonologist",
            "emphysema flare-up": "Pulmonologist",
            "covid-19 (moderate)": "Pulmonologist",

            # 🧠 Neurological
            "concussion with brief loss of consciousness": "Neurologist",
            "moderate seizure (controlled)": "Neurologist",
            "vertigo with imbalance": "Neurologist",
            "suspected meningitis (stable)": "Neurologist",
            "neuropathy with weakness": "Neurologist",

            # 🦴 Orthopedic
            "fracture (arm/leg)": "Orthopedic",
            "hip fracture (stable)": "Orthopedic",
            "dislocated shoulder": "Orthopedic",
            "stable spinal fracture": "Orthopedic",
            "ligament tear": "Orthopedic",

            # 🍽️ Gastrointestinal / Hepatic
            "appendicitis (non-ruptured)": "General Surgeon",
            "cholecystitis (gallbladder inflammation)": "Gastroenterologist",
            "gallstones with pain": "Gastroenterologist",
            "kidney stones (severe pain)": "Urologist",
            "pancreatitis (moderate)": "Gastroenterologist",
            "ulcer with bleeding (controlled)": "Gastroenterologist",
            "hepatitis with jaundice": "Hepatologist",

            # 🦠 Infectious Diseases
            "dengue fever (non-severe)": "Infectious Disease Specialist",
            "malaria (non-severe)": "Infectious Disease Specialist",
            "typhoid fever": "Infectious Disease Specialist",
            "severe influenza": "Infectious Disease Specialist",
            "hiv opportunistic infection": "Infectious Disease Specialist",
            "tuberculosis (active, stable)": "Pulmonologist",

            # 🤕 Trauma / Injuries
            "deep cut (controlled bleeding)": "General Surgeon",
            "second-degree burns": "Plastic Surgeon",
            "third-degree burns (small area)": "Plastic Surgeon",
            "eye injury (trauma)": "Ophthalmologist",
            "ear drum rupture": "ENT Specialist",
            "jaw fracture (stable)": "Maxillofacial Surgeon",

            # 👩‍🍼 Obstetrics & Gynecology
            "ectopic pregnancy (stable)": "Gynecologist",
            "pelvic inflammatory disease": "Gynecologist",
            "miscarriage (incomplete)": "Gynecologist",
            "severe menstrual bleeding": "Gynecologist",
            "ovarian cyst rupture (stable)": "Gynecologist",

            # 💉 Endocrine & Metabolic
            "diabetic ketoacidosis (mild)": "Endocrinologist",
            "hyperthyroidism crisis (controlled)": "Endocrinologist",
            "adrenal insufficiency crisis (stable)": "Endocrinologist",
            "hypoglycemia (controlled)": "Endocrinologist",

            # 🩸 Hematology
            "anemia (severe)": "Hematologist",
            "hemophilia with bleeding (controlled)": "Hematologist",
            "sickle cell crisis (moderate)": "Hematologist",
            "thrombocytopenia with petechiae": "Hematologist",

            # 🧴 Allergic / Immunology
            "severe allergic reaction (controlled)": "Allergist",
            "angioedema (airway stable)": "Allergist",
            "severe eczema flare": "Dermatologist",
            "autoimmune flare-up (e.g., lupus)": "Rheumatologist",

            # 👁️ Ophthalmology
            "corneal ulcer": "Ophthalmologist",
            "acute glaucoma (stable vision)": "Ophthalmologist",
            "eye trauma (not penetrating)": "Ophthalmologist",
            "retinal detachment (stable)": "Ophthalmologist",

            # 👂 ENT
            "tonsillitis with airway obstruction (mild)": "ENT Specialist",
            "mastoiditis": "ENT Specialist",
            "sinus infection with fever": "ENT Specialist",
            "epistaxis (controlled)": "ENT Specialist",

            # 🧴 Dermatology
            "cellulitis (spreading infection)": "Dermatologist",
            "psoriasis flare": "Dermatologist",
            "herpes zoster (shingles)": "Dermatologist",
            "scabies (severe)": "Dermatologist",

            # 🧠 Psychiatry
            "suicidal ideation (stable)": "Psychiatrist",
            "severe depression (urgent)": "Psychiatrist",
            "acute psychosis (non-violent)": "Psychiatrist",
            "manic episode (urgent)": "Psychiatrist",

            # 🚑 Others
            "moderate dehydration": "General Physician",
            "severe migraine": "Neurologist",
            "sepsis (stable blood pressure)": "Infectious Disease Specialist",
            "acute poisoning (stable airway)": "Toxicologist",
            "snake bite (stable)": "Toxicologist",
            "dog bite (non-severe)": "Infectious Disease Specialist"
        },
    "yellow": {
        # General moderate illnesses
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

        # Respiratory (non-severe)
        "bronchitis": "Pulmonologist",
        "mild asthma": "Pulmonologist",
        "allergic rhinitis": "ENT Specialist",
        "sinusitis": "ENT Specialist",
        "tonsillitis": "ENT Specialist",
        "mild covid-19 (no hypoxia)": "Pulmonologist",

        # Digestive
        "stomach pain": "Gastroenterologist",
        "gastritis": "Gastroenterologist",
        "acid reflux (gerd)": "Gastroenterologist",
        "constipation": "Gastroenterologist",
        "irritable bowel syndrome (ibs)": "Gastroenterologist",
        "food poisoning (moderate dehydration)": "Gastroenterologist",
        "jaundice (stable)": "Hepatologist",

        # Urinary & kidney
        "urinary tract infection (uti)": "Urologist",
        "kidney stones (small)": "Urologist",
        "bladder infection": "Urologist",
        "prostatitis": "Urologist",

        # Neurological (moderate)
        "migraine": "Neurologist",
        "epilepsy (controlled seizure)": "Neurologist",
        "tension headache": "Neurologist",
        "vertigo": "Neurologist",
        "parkinson's disease (stable)": "Neurologist",

        # Endocrine / metabolic
        "diabetes (controlled)": "Endocrinologist",
        "hypothyroidism": "Endocrinologist",
        "hyperthyroidism": "Endocrinologist",
        "polycystic ovarian syndrome (pcos)": "Gynecologist",
        "vitamin d deficiency": "General Physician",

        # Orthopedic
        "sprain": "Orthopedic",
        "ligament injury (partial tear)": "Orthopedic",
        "minor fracture (hairline)": "Orthopedic",
        "osteoarthritis (moderate)": "Orthopedic",
        "rheumatoid arthritis (controlled)": "Rheumatologist",
        "sciatica": "Orthopedic",
        "lower back pain": "Orthopedic",

        # Skin & infections
        "eczema": "Dermatologist",
        "psoriasis": "Dermatologist",
        "acne": "Dermatologist",
        "fungal infection (ringworm)": "Dermatologist",
        "allergic skin rash": "Dermatologist",
        "scabies": "Dermatologist",

        # Eye & ENT (non-severe)
        "conjunctivitis": "Ophthalmologist",
        "glaucoma (controlled)": "Ophthalmologist",
        "cataract (early stage)": "Ophthalmologist",
        "ear infection (otitis media)": "ENT Specialist",
        "hearing loss (moderate)": "ENT Specialist",

        # Heart (non-critical)
        "stable angina": "Cardiologist",
        "palpitations (non-emergency)": "Cardiologist",
        "mild hypertension": "Cardiologist",
        "cholesterol (hyperlipidemia)": "Cardiologist",

        # Women’s health
        "menstrual irregularities": "Gynecologist",
        "endometriosis (moderate)": "Gynecologist",
        "pelvic inflammatory disease (pid)": "Gynecologist",
        "urinary incontinence": "Gynecologist",
        "fibroids (non-severe)": "Gynecologist",

        # Pediatrics (moderate)
        "ear infection (child)": "Pediatrician",
        "viral fever (child)": "Pediatrician",
        "mild malnutrition": "Pediatrician",
        "worm infection": "Pediatrician",

        # Psychiatric / behavioral
        "anxiety disorder": "Psychiatrist",
        "depression (moderate)": "Psychiatrist",
        "insomnia": "Psychiatrist",
        "ocd (controlled)": "Psychiatrist",
        "bipolar disorder (stable)": "Psychiatrist",

        # Other moderate conditions
        "anemia (moderate)": "Hematologist",
        "sickle cell anemia (stable)": "Hematologist",
        "thalassemia (minor)": "Hematologist",
        "gout (moderate)": "Rheumatologist",
        "chronic fatigue syndrome": "General Physician",
        "autoimmune disorder (stable)": "Rheumatologist",
        "hepatitis b (chronic, stable)": "Hepatologist",
        "hiv (stable on art)": "Infectious Disease Specialist"
    },
     "green": {
        # General mild illnesses
        "common cold": "General Physician",
        "seasonal allergies": "Allergist / Immunologist",
        "mild headache": "General Physician",
        "seasonal flu (mild)": "General Physician",
        "fatigue (non-specific)": "General Physician",
        "mild dehydration": "General Physician",

        # Respiratory (mild/stable)
        "mild asthma (well controlled)": "Pulmonologist",
        "allergic rhinitis": "ENT Specialist",
        "sinusitis (mild)": "ENT Specialist",
        "tonsillitis (mild)": "ENT Specialist",
        "bronchitis (mild)": "Pulmonologist",
        "mild covid-19 (home isolation)": "General Physician",

        # Digestive (non-severe)
        "indigestion (dyspepsia)": "Gastroenterologist",
        "gastritis (mild)": "Gastroenterologist",
        "acid reflux (mild gerd)": "Gastroenterologist",
        "constipation": "Gastroenterologist",
        "irritable bowel syndrome (ibs)": "Gastroenterologist",
        "food intolerance (lactose, gluten)": "Gastroenterologist / Dietitian",
        "fatty liver (non-urgent)": "Hepatologist",
        "piles (non-bleeding, mild)": "Gastroenterologist",

        # Urinary & kidney (non-severe)
        "urinary tract infection (mild)": "Urologist",
        "kidney stones (small, non-urgent)": "Urologist",
        "benign prostatic hyperplasia (bph)": "Urologist",

        # Neurological (mild/stable)
        "migraine (non-severe)": "Neurologist",
        "tension headache": "Neurologist",
        "insomnia": "Neurologist / Psychiatrist",
        "vertigo (occasional)": "Neurologist",
        "parkinson's disease (early stage)": "Neurologist",

        # Endocrine / metabolic
        "diabetes (controlled)": "Endocrinologist",
        "hypothyroidism (stable)": "Endocrinologist",
        "hyperthyroidism (stable)": "Endocrinologist",
        "vitamin deficiency": "General Physician",
        "obesity (non-urgent)": "Dietitian / Endocrinologist",
        "polycystic ovarian syndrome (pcos)": "Gynecologist / Endocrinologist",

        # Orthopedic
        "mild back pain": "Orthopedic / Physiotherapist",
        "low back strain": "Physiotherapist",
        "sprain (non-severe)": "Orthopedic",
        "minor injuries (cuts, bruises)": "General Physician",
        "osteoarthritis (early stage)": "Orthopedic",
        "rheumatoid arthritis (stable)": "Rheumatologist",
        "osteoporosis (non-urgent)": "Orthopedic / Endocrinologist",

        # Skin & hair
        "acne (mild)": "Dermatologist",
        "dandruff": "Dermatologist",
        "hair fall": "Dermatologist / Trichologist",
        "eczema (mild)": "Dermatologist",
        "psoriasis (mild)": "Dermatologist",
        "fungal skin infection": "Dermatologist",
        "allergic skin rash": "Dermatologist",
        "vitiligo": "Dermatologist",
        "alopecia areata (mild)": "Dermatologist",

        # Eye & ENT (non-severe)
        "conjunctivitis (mild)": "Ophthalmologist",
        "dry eyes": "Ophthalmologist",
        "early cataract (non-urgent)": "Ophthalmologist",
        "hearing loss (non-severe)": "ENT Specialist",
        "chronic sinusitis (non-urgent)": "ENT Specialist",

        # Heart (non-critical)
        "mild hypertension (controlled)": "Cardiologist",
        "palpitations (non-urgent)": "Cardiologist",
        "cholesterol (hyperlipidemia, stable)": "Cardiologist",

        # Women’s health
        "menstrual irregularities": "Gynecologist",
        "pcos (stable)": "Gynecologist",
        "pregnancy (routine checkup)": "Gynecologist",
        "fibroids (small, non-severe)": "Gynecologist",

        # Pediatrics (non-severe)
        "mild viral fever (child)": "Pediatrician",
        "ear infection (mild, child)": "Pediatrician",
        "speech delay (child)": "Pediatrician / Speech Therapist",
        "mild malnutrition (child)": "Pediatrician",

        # Psychiatric / behavioral
        "anxiety disorder (mild)": "Psychiatrist",
        "depression (mild)": "Psychiatrist",
        "ocd (stable)": "Psychiatrist",
        "adhd (mild)": "Psychiatrist / Pediatric Neurologist",

        # Other mild / stable conditions
        "anemia (mild)": "Hematologist",
        "gout (mild)": "Rheumatologist",
        "autoimmune disorder (stable)": "Rheumatologist",
        "hemorrhoids (non-urgent)": "Gastroenterologist",
        "fibromyalgia": "Rheumatologist",
        "chronic fatigue syndrome": "General Physician",
        "post-surgical follow-up (stable)": "Surgeon"
    },
    "black": {}
}

# Doctor assignment function
def assign_doctor(tag, disease):
    tag = tag.lower()
    disease = disease.lower()

    if tag == "black":
        return "No doctor assigned (handled by mortuary unit)."

    if disease in rules.get(tag, {}):
        return rules[tag][disease]
    else:
        return "Doctor not found for given tag and disease."


# =========================
# Streamlit UI
# =========================
st.title("🏥 Triage Doctor Assignment System")

# Dropdown for triage tag
tag = st.selectbox("Select Triage Tag", ["Red", "Orange", "Yellow", "Green", "Black"])

# Text input for disease
disease = st.text_input("Enter Disease")

# Button to assign doctor
if st.button("Assign Doctor"):
    result = assign_doctor(tag, disease)
    st.success(f"✅ Assigned: {result}")
