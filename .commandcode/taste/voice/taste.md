# voice
- For voice consultation prompts: agent must ask only one question per response; never bundle multiple questions together in a single turn. Confidence: 0.75
- Keep consultation agent responses concise — 2-3 sentences max, one question at a time, no fluff or over-explaining. Confidence: 0.75
- Consultation prompt should produce a warm, professional tone with natural acknowledgments ("I am sorry you are feeling unwell", "Thank you for sharing that", "I understand") between each question, explaining why when asking for personal information. Confidence: 0.70
- Consultation prompt structure must match `test/checkprompt.py` format — dashed section separators and specific section headers ("PROFESSIONAL IDENTITY & APPROACH", "CLINICAL CONSULTATION FRAMEWORK", "CONSULTATION METHODOLOGY", "QUESTIONING STRATEGY", "COMMUNICATION STANDARDS", etc.). Confidence: 0.65
- Consultation prompt must instruct agent to ask for the patient's name. Confidence: 0.70
- Question strategy must use symptom-specific question sets (separate templates for fever, headache, cough, abdominal pain, chest pain, dizziness, rash) selected dynamically based on the patient's reported symptom — no generic "[symptom]" placeholder templates. Confidence: 0.65
- At consultation closure, agent must summarize the patient's information back to them (name, age, symptoms, duration, what they tried) and ask "Does that sound correct?" before proceeding with assessment and recommendations. Confidence: 0.70
