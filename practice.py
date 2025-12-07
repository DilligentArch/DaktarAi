

import os
import re
import difflib
from dotenv import load_dotenv
from pymongo import MongoClient
from pydantic import BaseModel

# --- LangChain / OpenAI imports (kept as in user's environment) ---
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain.schema.runnable import RunnableParallel

# ---------------- Load environment -----------------
load_dotenv()
MONGO_URI = os.getenv("uri") 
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
# Set temperature=0 for lower variance / less hallucination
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
Respond politely, explaining the possible disease and required doctor speciality.
DO NOT return JSON.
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
   
    if not d_name:
        return None, None

    # 1) exact match
    try:
        regex_exact = {"disease": {"$regex": f"^{re.escape(d_name)}$", "$options": "i"}}
        mapping = disease_map_col.find_one(regex_exact)
        if mapping:
            return mapping, "exact"

        # 2) aliases array (if you add aliases field to disease_map docs)
        mapping = disease_map_col.find_one({"aliases": {"$in": [d_name]}})
        if mapping:
            return mapping, "alias-array"

        # 3) substring match
        mapping = disease_map_col.find_one({"disease": {"$regex": re.escape(d_name), "$options": "i"}})
        if mapping:
            return mapping, "substring"

        # 4) fuzzy match using difflib
        candidates = []
        for doc in disease_map_col.find({}, {"disease": 1, "aliases": 1, "_id": 0}):
            d = doc.get("disease")
            if d:
                candidates.append(d.lower())
            aliases = doc.get("aliases") or []
            for a in aliases:
                candidates.append(a.lower())

        # unique candidates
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
        print("Error while searching disease_map:", e)

    return None, None

# ---------------- Main Loop ---------------- #

def main_loop():
    print("🤖 Welcome to Medical Assistant Chatbot")
    print("Type 'quit' anytime to exit.\n")

    while True:
        user_input = input("You : ")
        if user_input.lower().strip() == "quit":
            print("👋 Goodbye! Stay healthy.")
            break

        # Run both JSON prediction and conversational reply in parallel
        try:
            result = parallel_chain.invoke({"symptoms": user_input})
        except Exception as e:
            print("Error invoking LLM chain:", e)
            continue

        # print friendly reply (text)
        try:
            conversation_text = result.get("conversation")
            print("Bot:", conversation_text)
        except Exception:
            print("Bot: (no conversational output)")

        # parse JSON structured output
        try:
            raw_json = result.get("json")
            print("Raw JSON output from parser:", raw_json)

            if not raw_json:
                print("⚠️ No JSON disease info returned by the model. Skipping booking flow.")
                continue

            disease_info = raw_json  # should already be a dict via JsonOutputParser

            detected_disease_raw = disease_info.get("disease", "").strip()
            detected_speciality_raw = disease_info.get("speciality", "").strip()

            disease_name_norm = normalize_text(detected_disease_raw)
            print(f"Detected disease (raw): '{detected_disease_raw}' -> normalized: '{disease_name_norm}'")
            print(f"Detected speciality from model (raw): '{detected_speciality_raw}'")

            # robust mapping lookup
            mapping, how = find_disease_mapping(disease_name_norm)
            if mapping:
                speciality = mapping.get("speciality")
                print(f"Mapping found by {how}: disease='{mapping.get('disease')}', speciality='{speciality}'")
            else:
                # fallback to model returned speciality if no mapping found
                speciality = detected_speciality_raw or None
                print("No mapping found in disease_map. Falling back to model's speciality:", speciality)

        except Exception as e:
            print("⚠️ Sorry, I couldn’t detect the disease properly.", e)
            continue

        # ---------------- Doctor Lookup (case-insensitive) ---------------- #
        if not speciality:
            print("⚠️ No speciality determined; cannot find doctor.")
            continue

        # try exact case-insensitive match on speciality
        doctor = doctors_col.find_one({"speciality": {"$regex": f"^{re.escape(speciality)}$", "$options": "i"}})

        if not doctor:
            # try substring match
            doctor = doctors_col.find_one({"speciality": {"$regex": re.escape(speciality), "$options": "i"}})

        if not doctor:
            available_specialities = doctors_col.distinct("speciality")
            print(f"⚠️ Sorry, no doctor available for '{speciality}'. Available specialities: {available_specialities}")
            continue

        # Found a doctor
        print(f"Bot: I recommend {doctor['name']} ({doctor['speciality']}).")
        print(f"     Availability: {doctor['availability']['days']} at {doctor['availability']['start_time']}")

        confirm = input("Do you want to book an appointment? (yes/no): ").strip().lower()
        if confirm != "yes":
            print("Bot: Okay, let me know if you need help again.\n")
            continue

        # ---------------- Appointment Booking ---------------- #
        name = input("Please enter your full name: ")
        email = input("Please enter your email: ")
        phone = input("Please enter your phone number: ")
        visit_day = input(f"Choose a visit day from {doctor['availability']['days']}: ")

        appointment = {
            "patient_name": name,
            "patient_email": email,
            "patient_phone": phone,
            "doctor_name": doctor["name"],
            "speciality": doctor["speciality"],
            "date": visit_day,
            "time": doctor["availability"]["start_time"],
            "status": "Scheduled"
        }
        appointments_col.insert_one(appointment)
        print(f"✅ Appointment booked with {doctor['name']} on {visit_day} at {doctor['availability']['start_time']}\n")


if __name__ == "__main__":
    main_loop()


