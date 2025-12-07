
import os
import re
import difflib
from dotenv import load_dotenv
from pymongo import MongoClient
from pydantic import BaseModel



import streamlit as st

# --- LangChain / OpenAI imports (keep as in your environment) ---
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain.schema.runnable import RunnableParallel

# ---------------- Load environment -----------------
load_dotenv()
MONGO_URI = os.getenv("uri") or os.getenv("MONGO_URI")
if not MONGO_URI:
    raise RuntimeError("MongoDB URI not found. Please set `uri` in your .env file.")

# ---------------- MongoDB Connection ----------------
client = MongoClient(MONGO_URI)

# Database & collections
db = client["Medical_Chatbot"]
doctors_col = db["doctors"]
appointments_col = db["appointments"]
disease_map_col = db["disease_map"]

# ---------------- LLM Model (deterministic) ----------------
# Set temperature=0 for deterministic outputs
model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ---------------- JSON SCHEMA ---------------- #
class DiseaseInfo(BaseModel):
    disease: str
    speciality: str

json_parser = JsonOutputParser(pydantic_object=DiseaseInfo)

# Fetch canonical disease list from DB so we can force the model to choose one
allowed_diseases = disease_map_col.distinct("disease") or []
allowed_diseases_display = ", ".join(allowed_diseases)

json_prompt = ChatPromptTemplate.from_template("""
You are a medical assistant bot.
The user will give symptoms.
Choose exactly one disease from the ALLOWED_DISEASES list (match one entry exactly).
Return only JSON following the format instructions.

ALLOWED_DISEASES: {allowed_diseases}

{format_instructions}

User symptoms: {symptoms}
""").partial(
    format_instructions=json_parser.get_format_instructions(),
    allowed_diseases=allowed_diseases_display
)

json_chain = json_prompt | model | json_parser

# ---------------- Conversation Chain (friendly text) ---------------- #
chat_prompt = ChatPromptTemplate.from_template("""
You are a friendly medical assistant.
The user has the following symptoms: "{symptoms}".

Your response must include:
1. A simple explanation of what the symptoms might indicate.
2. Which type of doctor the user should consult and why.
3. Clear next steps the user should follow (example: rest, hydration, lab test suggestions, when to seek urgent care, etc.).
4. Keep the explanation friendly, short, and easy to understand.
5. DO NOT return JSON.
IMPORTANT:
- Do NOT use Markdown.


""")

chat_chain = chat_prompt | model | StrOutputParser()

# ---------------- Run in Parallel ---------------- #
parallel_chain = RunnableParallel(
    json=json_chain,
    conversation=chat_chain
)

# ---------------- Helpers for robust matching ---------------- #
def normalize_text(s: str) -> str:
    """Lowercase, remove punctuation (except numbers), normalize whitespace."""
    s = s or ""
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s

def find_disease_mapping(d_name: str):
    """Robust lookup in disease_map collection."""
    if not d_name:
        return None, None
    try:
        regex_exact = {"disease": {"$regex": f"^{re.escape(d_name)}$", "$options": "i"}}
        mapping = disease_map_col.find_one(regex_exact)
        if mapping:
            return mapping, "exact"

        mapping = disease_map_col.find_one({"aliases": {"$in": [d_name]}})
        if mapping:
            return mapping, "alias-array"

        mapping = disease_map_col.find_one({"disease": {"$regex": re.escape(d_name), "$options": "i"}})
        if mapping:
            return mapping, "substring"

        candidates = []
        for doc in disease_map_col.find({}, {"disease": 1, "aliases": 1, "_id": 0}):
            d = doc.get("disease")
            if d:
                candidates.append(d.lower())
            aliases = doc.get("aliases") or []
            for a in aliases:
                candidates.append(a.lower())

        candidates = list(set(candidates))
        matches = difflib.get_close_matches(d_name, candidates, n=3, cutoff=0.6)
        if matches:
            chosen = matches[0]
            mapping = disease_map_col.find_one({
                "$or": [
                    {"disease": {"$regex": f"^{re.escape(chosen)}$", "$options": "i"}},
                    {"aliases": {"$in": [chosen]}}
                ]
            })
            if mapping:
                return mapping, f"fuzzy({chosen})"

    except Exception as e:
        st.error(f"Error while searching disease_map: {e}")

    return None, None

# ---------------- Streamlit UI (colorful) ---------------- #
st.set_page_config(page_title="Medical Assistant", layout="centered")
# Global CSS: fonts, card styles, button colors (works on most Streamlit versions)
st.markdown(
    """
    <style>
    :root{
      --bg:#0b1220;
      --card:#071226;
      --muted:#9aa6b2;
      --accent:#06b6d4;
      --accent-2:#60a5fa;
      --accent-3:#34d399;
      --glass: rgba(255,255,255,0.03);
      --radius:14px;
    }
    html, body, [class*="css"]  {
      background: linear-gradient(180deg,#04111a 0%, #071226 100%) !important;
      color: #e6f5ff;
    }
    .page-title { font-family: Inter, Roboto, "Segoe UI", sans-serif; font-weight:700; color: #dbeafe; }
    .card {
      background: linear-gradient(90deg, rgba(10,25,41,0.9), rgba(7,18,38,0.85));
      border-radius: var(--radius);
      padding: 14px;
      box-shadow: 0 8px 30px rgba(3,8,18,0.6);
      border: 1px solid rgba(255,255,255,0.03);
    }
    .muted { color: var(--muted); font-size:13.5px; }
    .label { color:#c7f9ef; font-weight:600; }
    .badge { display:inline-block; padding:6px 10px; border-radius:999px; font-size:13px; margin-right:6px; }
    .badge-primary { background: linear-gradient(90deg,#075985,#0ea5a3); color: white; }
    .badge-accent { background: linear-gradient(90deg,#065f46,#34d399); color: white; }
    .doctor-card { background: linear-gradient(90deg,#021826,#04273a); padding:14px; border-radius:12px; border-left:6px solid var(--accent); }
    .doctor-name { font-size:18px; font-weight:700; color:#e6fff9; }
    .doctor-meta { color:#cfeffd; font-size:14px; margin-top:6px; }
    .btn { background: linear-gradient(90deg,#2563eb,#06b6d4); color: white; padding:8px 14px; border-radius:10px; display:inline-block; font-weight:600; text-decoration:none; }
    .secondary { background: transparent; border:1px solid rgba(255,255,255,0.06); color:#dbeafe; padding:6px 12px; border-radius:8px; }
    .form-card { background: linear-gradient(180deg, rgba(2,6,23,0.6), rgba(4,10,19,0.5)); padding:12px; border-radius:12px; border:1px solid rgba(255,255,255,0.03); }
    .success-card { background: linear-gradient(90deg,#064e3b,#065f46); padding:12px; border-radius:10px; color:#dfffe6; }
    .info-card { background: linear-gradient(90deg,#0b1220,#04213a); padding:12px; border-radius:10px; color:#d9f0ff; }
    /* Style native Streamlit buttons when possible */
    .stButton>button:first-child {
      background: linear-gradient(90deg,#2563eb,#06b6d4) !important;
      color: white !important;
      border-radius:10px !important;
      padding: 8px 14px !important;
      font-weight:600 !important;
    }
    .stButton>button[aria-pressed="true"] {
      box-shadow: 0 6px 18px rgba(2,6,23,0.6) !important;
    }
    /* smaller input styles (visual only) */
    .stTextInput>div>div>input, .stTextArea>div>div>textarea {
      background: rgba(255,255,255,0.02) !important;
      border-radius:10px !important;
      border:1px solid rgba(255,255,255,0.03) !important;
      color: #e6f5ff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# page header
st.markdown('<div class="page-title">🩺 Medical Assistant Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="muted">Describe symptoms and get a suggested doctor + appointment booking.</div>', unsafe_allow_html=True)
st.write("")  # small gap

# session state initialization
if 'analyzed' not in st.session_state:
    st.session_state['analyzed'] = False
if 'booking_confirmed' not in st.session_state:
    st.session_state['booking_confirmed'] = False
if 'last_appointment' not in st.session_state:
    st.session_state['last_appointment'] = None

# Symptoms input inside a card
st.markdown('<div class="card"><div style="display:flex;justify-content:space-between;align-items:center;">'
            '<div><strong style="font-size:15px;">Describe your symptoms</strong><div class="muted" style="margin-top:4px;">Be as specific as possible (pain, duration, location, severity).</div></div>'
            '<div style="text-align:right;"><span class="badge badge-primary">private</span></div>'
            '</div></div>', unsafe_allow_html=True)
symptoms = st.text_area("", height=160, key="symptoms_input")

col1, col2 = st.columns([1, 1])
with col1:
    if st.button("Analyze Symptoms"):
        st.session_state['analyzed'] = True
with col2:
    if st.button("Clear"):
        st.session_state['analyzed'] = False
        st.session_state['booking_confirmed'] = False
        st.session_state['last_appointment'] = None
        st.session_state['symptoms_input'] = ""
        # Streamlit automatically reruns after button click

# Main analyze + booking UI (runs when user clicked Analyze)
if st.session_state['analyzed']:
    if not (st.session_state.get('symptoms_input', "").strip()):
        st.warning("Please enter some symptoms before analyzing.")
    else:
        with st.spinner("Analyzing with the medical assistant..."):
            try:
                result = parallel_chain.invoke({"symptoms": st.session_state['symptoms_input']})
            except Exception as e:
                st.error(f"Error invoking LLM chain: {e}")
                result = None

        if result:
            conversation_text = result.get("conversation")
            # Colorful Assistant explanation (gradient card)
            if conversation_text:
                safe_html = conversation_text.replace("\n", "<br/>")
                st.markdown(
                    f"""
                    <div class="card" style="margin-top:10px;">
                      <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div style="font-weight:700; font-size:15px; color:#e6fff9;">🔎 Assistant explanation</div>
                        
                      </div>
                      <div style="margin-top:10px; font-size:14px; line-height:1.6; color:#dffbf5;">
                        {safe_html}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.write("(No conversational output)")

            raw_json = result.get("json")
            if not raw_json:
                st.warning("Could not extract structured disease info from the model.")
            else:
                disease_info = raw_json
                detected_disease_raw = disease_info.get("disease", "").strip()
                detected_speciality_raw = disease_info.get("speciality", "").strip()

                disease_name_norm = normalize_text(detected_disease_raw)

                # Detected metadata in a small info row
                st.markdown(
                    f"""
                    <div style="display:flex; gap:12px; margin-top:10px;">
                      <div class="badge badge-accent">Disease: {detected_disease_raw or '—'}</div>
                      <div class="badge badge-primary">Speciality: {detected_speciality_raw or '—'}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                mapping, how = find_disease_mapping(disease_name_norm)
                if mapping:
                    speciality = mapping.get("speciality")
                    # intentionally hidden mapping message (available if you want to expose)
                else:
                    speciality = detected_speciality_raw or None
                    st.info("No mapping found in disease_map. Falling back to model's speciality.")

                if not speciality:
                    st.error("No speciality determined; cannot find doctor.")
                else:
                    doctor = doctors_col.find_one({"speciality": {"$regex": f"^{re.escape(speciality)}$", "$options": "i"}})
                    if not doctor:
                        doctor = doctors_col.find_one({"speciality": {"$regex": re.escape(speciality), "$options": "i"}})

                    if not doctor:
                        available_specialities = doctors_col.distinct("speciality")
                        st.error(f"Sorry, no doctor available for '{speciality}'. Available specialities: {available_specialities}")
                    else:
                        # Doctor card
                        st.markdown(
                            f"""
                            <div class="doctor-card" style="margin-top:14px;">
                                <div style="display:flex; justify-content:space-between; align-items:center;">
                                    <div>
                                        <div class="doctor-name">🩺 {doctor['name']}</div>
                                        <div class="doctor-meta">{doctor['speciality']}</div>
                                    </div>
                                    <div style="text-align:right;">
                                        <div class="muted">Availability</div>
                                        <div style="font-weight:700; margin-top:6px;">{doctor['availability']['days']}<div style="font-size:13px; color:#cfeffd;">{doctor['availability']['start_time']}</div></div>
                                    </div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        # Booking form inside a styled form-card
                        st.markdown('<div class="form-card" style="margin-top:12px;">', unsafe_allow_html=True)
                        st.subheader("Book an appointment")
                        with st.form(key="booking_form"):
                            pname = st.text_input("Full name", value="")
                            pemail = st.text_input("Email", value="")
                            pphone = st.text_input("Phone number", value="")
                            days = doctor.get('availability', {}).get('days')
                            if isinstance(days, list):
                                pday = st.selectbox("Choose a visit day", days)
                            else:
                                pday = st.text_input("Visit day (e.g. 2025-09-30)", value=str(days))

                            submit = st.form_submit_button("Confirm booking")
                        st.markdown('</div>', unsafe_allow_html=True)

                        if submit:
                            if not (pname and pemail and pphone and pday):
                                st.error("Please fill all booking fields before confirming.")
                            else:
                                appointment = {
                                    "patient_name": pname,
                                    "patient_email": pemail,
                                    "patient_phone": pphone,
                                    "doctor_name": doctor["name"],
                                    "speciality": doctor["speciality"],
                                    "date": pday,
                                    "time": doctor["availability"]["start_time"],
                                    "status": "Scheduled"
                                }
                                try:
                                    appointments_col.insert_one(appointment)
                                    # Persist confirmation to session state
                                    st.session_state['booking_confirmed'] = True
                                    st.session_state['last_appointment'] = appointment
                                  
                                except Exception as e:
                                    st.error(f"Failed to save appointment: {e}")

# persistent booking confirmation (visible across reruns)
if st.session_state.get('booking_confirmed'):
    ap = st.session_state.get('last_appointment') or {}
    st.markdown(
        f'<div class="success-card" style="margin-top:14px;">'
        f'✅ <strong>Appointment booked</strong> with {ap.get("doctor_name", "the doctor")} on {ap.get("date", "")} at {ap.get("time", "")}'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="info-card" style="margin-top:8px;">'
        "Your appointment is confirmed. You'll receive an email confirmation shortly. "
        "If you'd like to reschedule or cancel, please reply here or contact the clinic. "
        "Wishing you a speedy recovery!"
        '</div>',
        unsafe_allow_html=True,
    )

# Footer small note
st.markdown('<div class="muted" style="margin-top:18px;font-size:12px;">Tip: Use the Clear button to start a new query.</div>', unsafe_allow_html=True)

if __name__ == '__main__':
    # This text is only shown if the file is executed directly as script (Streamlit will ignore)
    pass
