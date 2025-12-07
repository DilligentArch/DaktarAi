# **DoctorAi – Smart Medical Assistant Chatbot**

DoctorAi is an intelligent medical assistant chatbot built using **Streamlit**, **LangChain**, **OpenAI GPT models**, and **MongoDB**.
It helps users:

* Analyze symptoms
* Suggest possible diseases
* Identify the correct medical **speciality**
* Recommend a doctor from your database
* Allow users to **book appointments**
* Provide friendly, non-technical health guidance

<img width="1163" height="816" alt="Screenshot 2025-11-26 213254" src="https://github.com/user-attachments/assets/ac1262cc-0740-40cc-af43-4b09b9351e2c" />
<img width="1080" height="882" alt="Screenshot 2025-11-26 213401" src="https://github.com/user-attachments/assets/6c1d3b5b-2e8a-49b6-bbe3-90455e1340f6" />
<img width="1101" height="976" alt="Screenshot 2025-11-26 213507" src="https://github.com/user-attachments/assets/d7c5b6af-b976-4849-ae84-c3de95e07e5f" />




DoctorAi uses a **hybrid LLM pipeline** that provides:

1. **Structured diagnosis JSON** (disease + speciality)
2. **Conversational explanation** in simple language

Both run **in parallel** for speed and accuracy.

---

## 🚀 **Features**

### 🔬 Symptom Analysis

* User inputs symptoms in natural language.
* LLM identifies **one single disease** (strictly chosen from DB-stored allowed diseases).
* Provides speciality recommendation.

### 💬 Friendly Medical Guidance

* Clear explanation of possible condition.
* Step-by-step suggestions such as rest, hydration, lab tests, emergency triggers.
* No technical jargon.

### 🩺 Intelligent Doctor Matching

* Smart disease → speciality → doctor pipeline.
* Multiple matching strategies:

  * Exact match
  * Alias match
  * Substring match
  * Fuzzy matching

### 📅 Appointment Booking System

* Select doctor availability.
* User enters personal details.
* Saves appointment to MongoDB.

### 🎨 Modern UI

* Built with Streamlit + custom CSS
* Dark, gradient-based theme
* Stylish input boxes, cards, prompts, badges

### 🧠 Tech Stack

* **Python**
* **Streamlit**
* **LangChain**
* **OpenAI GPT-4o-mini**
* **MongoDB (Atlas / Local)**
* **Pydantic** (JSON validation)
* **difflib** (fuzzy matching)

---

## 🛠️ Installation

### 1️⃣ Clone the Repo

```bash
git clone https://github.com/yourusername/DoctorAi.git
cd DoctorAi
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Environment Variables

Create a `.env` file:

```env
MONGO_URI=your-mongodb-uri
OPENAI_API_KEY=your-openai-api-key
```

You may also use:

```env
uri=your-mongodb-uri
```

### 4️⃣ Create MongoDB Collections

Database: `Medical_Chatbot`

Collections:

#### **1. doctors**

```json
{
  "name": "Dr. Alex Carter",
  "speciality": "Cardiology",
  "availability": {
    "days": ["Sunday","Tuesday","Thursday"],
    "start_time": "4 PM - 8 PM"
  }
}
```

#### **2. disease_map**

```json
{
  "disease": "migraine",
  "aliases": ["severe headache", "head pain"],
  "speciality": "Neurology"
}
```

#### **3. appointments**

Filled automatically when users book.

---

## ▶️ Run the Project

```bash
streamlit run app.py
```

The app will launch at:

```
http://localhost:8501
```

---

## 🧩 Project Architecture

### **Symptom Analysis Pipeline**

```
Symptoms → Parallel LLM Chain → 
    (1) JSON disease classification
    (2) Friendly explanation text
```

### **Disease Mapping Layer**

* Normalizes disease name
* Performs:

  * Exact DB match
  * Alias lookup
  * Substring match
  * Fuzzy matching
* Returns speciality

### **Doctor Matching Layer**

```
Speciality → Fetch doctor → Display → Appointment form
```

### **Appointment Saving**

```python
appointments_col.insert_one(appointment_dict)
```

---

## 📸 User Interface

* Gradient dark theme
* Cards for disease info, doctor info, chat explanation
* Stylish form for appointment booking
* Success and info cards after booking

---



## ⚠️ Disclaimer

DoctorAi is **not a replacement for medical professionals**.
It only provides **suggestions**, not medical diagnoses.

---

## 🤝 Contributing

Pull requests are welcome!
Feel free to fork and enhance the UI, add new disease mappings, or improve doctor specialization logic.

---


