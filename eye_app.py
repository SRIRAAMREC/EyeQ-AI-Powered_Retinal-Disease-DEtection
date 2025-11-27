import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.optimizers import Adam
from PIL import Image
from fpdf import FPDF
import base64
import datetime
import tempfile
import os
import google.generativeai as genai
from dotenv import load_dotenv

# ✅ Load .env file for your Gemini API key
load_dotenv()

# ✅ Configure Gemini API
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# ✅ Initialize Gemini model
gemini_model = genai.GenerativeModel("gemini-2.0-flash")

# Streamlit page config
st.set_page_config(layout="wide")

# Custom CSS
st.markdown("""
    <style>
        .main .block-container {
            padding: 2rem 5rem;
        }
        h1, h2, h3 {
            color: #1f77b4;
        }
        .stTextInput > div > div > input,
        .stNumberInput > div > div > input,
        .stSelectbox > div > div > div {
            border: 1px solid #ccc;
            border-radius: 0.5rem;
            padding: 0.5rem;
        }
        .stButton>button {
            background-color: #1f77b4;
            color: white;
            border-radius: 0.5rem;
            padding: 0.6rem 1.2rem;
            font-weight: bold;
        }
        .stDownloadButton>button {
            background-color: #28a745;
            color: white;
            border-radius: 0.5rem;
            padding: 0.6rem 1.2rem;
            font-weight: bold;
        }
    </style>
""", unsafe_allow_html=True)

# Class labels - Updated to match actual model output (2 classes)
class_labels = ['Healthy', 'Unhealthy']
img_size = (224, 224)

# ✅ Proper model loading & compilation (fixes "always Cataract")
@st.cache_resource
def load_keras_model():
    model = load_model(
        r"D:\College\Projects\Final yr project\new\retinal_disease_20250816-065524.h5",
        compile=False
    )
    model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

model = load_keras_model()



# ✅ Gemini-based treatment function
def get_treatment_and_risk(disease):
    try:
        prompt = (
            f"Provide a clear, detailed treatment plan and risk assessment for {disease}. "
            "Give the response in bullet points. Include treatments, follow-up advice, and warning signs."
        )
        response = gemini_model.generate_content(prompt)
        if hasattr(response, "text") and response.text:
            return response.text
        elif hasattr(response, "content") and response.content:
            return response.content
        else:
            return str(response)
    except Exception as e:
        return f"Error fetching treatment information: {e}"

# ✅ PDF generation function
def create_pdf_report(patient_info, image_path, prediction, confidence, treatment):
    class PDF(FPDF):
        def header(self):
            self.set_font('Arial', 'B', 20)
            self.set_text_color(31, 119, 180) # Blue header
            self.cell(0, 10, 'EYEQ - AI Powered Retinal Disease Detector', 0, 1, 'C')
            self.ln(5)
            self.set_draw_color(200, 200, 200)
            self.set_line_width(0.5)
            self.line(10, 25, 200, 25)
            self.ln(10)

        def section_title(self, title):
            self.set_font('Arial', 'B', 14)
            self.set_text_color(0, 0, 0)
            self.set_fill_color(240, 240, 240)
            self.cell(0, 10, f"  {title}", 0, 1, 'L', fill=True)
            self.ln(4)

        def section_kv(self, key, value):
            self.set_font('Arial', 'B', 11)
            self.set_text_color(50, 50, 50)
            self.cell(45, 7, key, 0, 0)
            self.set_font('Arial', '', 11)
            self.set_text_color(0, 0, 0)
            self.cell(0, 7, value, 0, 1)

        def section_body(self, text):
            self.set_font('Arial', '', 11)
            self.set_text_color(0, 0, 0)
            self.multi_cell(0, 6, text)
            self.ln()

    def clean_markdown(text):
        # Remove bold markers and other common markdown
        text = text.replace('**', '').replace('__', '')
        return text

    pdf = PDF()
    pdf.add_page()
    
    # Patient Info
    pdf.section_title("Patient Information")
    pdf.section_kv("Name:", patient_info['name'])
    pdf.section_kv("Age:", str(patient_info['age']))
    pdf.section_kv("Gender:", patient_info['gender'])
    pdf.section_kv("Date:", datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    pdf.ln(5)

    # Image
    pdf.section_title("Retinal Image Analysis")
    # Center image (A4 width is 210mm)
    pdf.image(image_path, x=65, w=80)
    pdf.ln(5)

    # Diagnosis
    pdf.section_title("Diagnosis Results")
    
    # Highlight Prediction
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(45, 10, "Predicted Condition:", 0, 0)
    
    # Make the condition stand out
    pdf.set_font('Arial', 'B', 14)
    if "Healthy" in prediction or "Normal" in prediction:
        pdf.set_text_color(40, 167, 69) # Green
    else:
        pdf.set_text_color(220, 53, 69) # Red
        
    pdf.cell(0, 10, prediction, 0, 1)
    
    pdf.set_text_color(0, 0, 0) # Reset
    pdf.section_kv("Confidence Score:", f"{confidence:.2f}%")
    pdf.ln(5)

    # Treatment
    pdf.section_title("Treatment Plan & Risk Assessment")
    clean_treatment = clean_markdown(treatment)
    pdf.section_body(clean_treatment)

    # Fix for Windows PermissionError: Close the file before returning path
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    temp_file.close() # Close the handle so FPDF can write to it
    pdf_path = temp_file.name
    pdf.output(pdf_path)

    return pdf_path

# ✅ Streamlit UI
st.title("👁️ EYEQ - AI Powered Retinal Disease Detector")
st.markdown("Upload a retinal image and enter patient info to receive an AI-generated diagnosis, treatment plan, and downloadable report.")

with st.form("patient_info"):
    st.subheader("Patient Information")
    name = st.text_input("Patient Name")
    age = st.number_input("Age", min_value=1, max_value=120)
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    uploaded_file = st.file_uploader("Upload Retinal Image", type=["jpg", "png", "jpeg"])
    submitted = st.form_submit_button("Submit")

# ✅ Processing submission
if submitted and uploaded_file is not None and name:
    with st.spinner("Analyzing retinal image and generating report..."):
        image_pil = Image.open(uploaded_file)
        
        # Convert to RGB if needed (some images might be in different color spaces)
        if image_pil.mode != 'RGB':
            image_pil = image_pil.convert('RGB')
            
        img = image_pil.resize(img_size)
        img_array = image.img_to_array(img)
        
        # Ensure proper normalization
        img_array = np.expand_dims(img_array, axis=0).astype("float32") / 255.0

        prediction = model.predict(img_array)
        st.write(f"Debug - Raw Prediction Probabilities: {prediction}")
        
        predicted_class = class_labels[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        treatment = get_treatment_and_risk(predicted_class)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📋 Patient Details")
        st.write(f"**Name:** {name}")
        st.write(f"**Age:** {age}")
        st.write(f"**Gender:** {gender}")
        st.image(image_pil, caption='Retinal Image', width=300)

    with col2:
        st.subheader("🔍 Diagnosis Results")
        st.markdown(f"**Predicted Condition:** <span style='color:#50C878; font-size:20px;'>{predicted_class}</span>", unsafe_allow_html=True)
        st.markdown(f"**Confidence Score:** <span style='color:#39FF14; font-size:20px;'>{confidence:.2f}%</span>", unsafe_allow_html=True)
        st.subheader("💊 Treatment Plan & Risk Assessment")
        st.write(treatment)

    patient_info = {"name": name, "age": age, "gender": gender}

    # Fix for Windows PermissionError: Close the file before using it
    temp_img = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    temp_img.close()
    image_pil.save(temp_img.name)

    pdf_path = create_pdf_report(patient_info, temp_img.name, predicted_class, confidence, treatment)

    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    st.download_button(
        label="📄 Download Full Report (PDF)",
        data=pdf_bytes,
        file_name=f"EYEQ_Report_{name.replace(' ', '_')}_{datetime.datetime.now().strftime('%Y%m%d')}.pdf",
        mime="application/pdf"
    )

elif submitted and not name:
    st.error("Please enter patient name.")
elif submitted and not uploaded_file:
    st.error("Please upload an eye image.")
