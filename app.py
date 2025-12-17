# app.py

# 1. Imports
import streamlit as st
import os
import os.path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError  # The current location for APIError
import pypdf

# 2. Configuration & Secrets
load_dotenv()
# Read the GEMINI_API_KEY from your secure .env file
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") 

# -----------------------------------------------------------
# CORE APPLICATION FUNCTIONS
# -----------------------------------------------------------

# Function (of lender guides) to read the folders inside knowledge_base/guides
def get_lender_guides():
    # The path to your private guide directory (safe because it's ignored by Git)
    GUIDE_PATH = "knowledge_base/guides"
    
    try:
        # Check if the directory exists
        if not os.path.exists(GUIDE_PATH):
            st.error(f"Required directory not found: {GUIDE_PATH}")
            return []
            
        # Filter the list to include only actual folders (not hidden files like .DS_Store)
        guides = [d for d in os.listdir(GUIDE_PATH) 
                  if os.path.isdir(os.path.join(GUIDE_PATH, d)) and not d.startswith('.')]
        
        return sorted(guides)
    except Exception as e:
        st.error(f"Error reading guides directory: {e}")
        return []

# --- HELPER FUNCTION: PDF TEXT EXTRACTION ---
def extract_text_from_pdf(file_path):
    """Uses pypdf to extract text content from a PDF file."""
    try:
        reader = pypdf.PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        # Handle cases where the file might be encrypted or corrupted
        return f"ERROR: Could not read PDF file. Details: {e}"

# --- PHASE 1 CORE FUNCTION: DATA EXTRACTION ---
def extract_data_with_gemini(input_mode, data, api_key):
    """Handles file/text input, calls Gemini Flash for extraction, and returns JSON string."""

    # 1. Initialize Gemini Client
    try:
        # The client will automatically pick up the API key from the GEMINI_API_KEY environment variable.
        client = genai.Client()

    except Exception as e:
        st.error(f"Failed to initialize Gemini Client: {e}")
        return None
        
    contents = []
    files_to_delete = []
    
    # Use the Flash model for cost-effective, fast extraction, regardless of sidebar selection. (Might change in the future.)
    MODEL_TO_USE = "gemini-2.5-flash" 

    # ... variable initialization
    try:
        # 1. Ingestion
        # A. Handle File Upload (Security Critical)
        if input_mode == 'Upload Documents (PDF/Image)':
            st.info("Uploading file to Gemini for secure, temporary analysis...")
            
            # Use tempfile to handle Streamlit UploadedFile object locally
            import tempfile
            temp_dir = tempfile.gettempdir()
            temp_path = os.path.join(temp_dir, data.name)
            
            # Write the uploaded bytes to the temporary file
            with open(temp_path, "wb") as f:
                f.write(data.getvalue())

            # Upload the file to the Gemini service
            gemini_file = client.files.upload(file=temp_path)
            
            # Crucial step: Store file objects to ensure secure deletion later
            contents.append(gemini_file)
            files_to_delete.append(gemini_file)
            
            # Clean up the local temp file immediately
            os.remove(temp_path) 
            
            st.success(f"File {data.name} uploaded successfully.")
            
        # B. Handle Text/Narrative Paste or Structured Form Input
        elif input_mode == 'Paste Narrative/Data':
            contents.append(f"Borrower Narrative/Data: {data}")

        # 2. The Extraction Prompt (Forces JSON output)
        extraction_prompt = """
        You are a highly analytical data extraction engine for a mortgage broker.
        Your task is to meticulously scan the provided document(s) or text narrative.
        You MUST extract the core financial variables needed for a mortgage pre-qualification.

        If information is clearly present, use it. If information is missing or estimated, list it in the 'missing_data' array.
        
        Output ONLY a strictly valid JSON object adhering to this schema:
        {
          "borrower_income_source": "string (e.g., W-2, Self-Employed, Retirement)",
          "monthly_gross_income_est": "float (the calculated monthly average, 0.00 if N/A)",
          "total_monthly_debt_payments": "float (all recurring debts like car, credit card, 0.00 if N/A)",
          "estimated_property_value": "float (0.00 if N/A)",
          "target_loan_amount": "float (0.00 if N/A)",
          "estimated_fico": "integer (0 if N/A)",
          "missing_critical_data": ["List any variables from this schema that could not be found or were estimated."]
        }
        """
        contents.append(extraction_prompt)

        # 2.5 Define the strict JSON schema required by the API
        # This structure MUST match the prompt's requested structure exactly.
        JSON_SCHEMA = types.Schema(
            type=types.Type.OBJECT,
            properties={
                "borrower_income_source": types.Schema(type=types.Type.STRING, description="W-2, Self-Employed, etc."),
                "monthly_gross_income_est": types.Schema(type=types.Type.NUMBER, description="Calculated monthly income average."),
                "total_monthly_debt_payments": types.Schema(type=types.Type.NUMBER, description="Sum of all recurring monthly debt payments."),
                "estimated_property_value": types.Schema(type=types.Type.NUMBER, description="Estimated value of the subject property."),
                "target_loan_amount": types.Schema(type=types.Type.NUMBER, description="The loan amount the borrower is requesting."),
                "estimated_fico": types.Schema(type=types.Type.INTEGER, description="Estimated credit score."),
                "missing_critical_data": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING), description="List of fields that were missing or had to be estimated.")
            },
            required=["borrower_income_source", "monthly_gross_income_est", "total_monthly_debt_payments"] # Mandate minimum required fields
        )

        # 3. Call the Gemini Model
        response = client.models.generate_content(
            model=MODEL_TO_USE, 
            contents=contents,
            config=types.GenerateContentConfig(
                # Enforce JSON output for clean, structured data
                response_mime_type="application/json",
                response_schema=JSON_SCHEMA,
            )
        )
        return response.text

    except APIError as e:
        st.error(f"Gemini API Error: Check your API key or contact Google support. Details: {e}")
        return None
    except Exception as e:
        st.error(f"An unexpected error occurred during analysis: {e}")
        return None
        
    finally:
        # 4. Crucial Cleanup Step: Delete files from the Gemini service
        # This ensures privacy and prevents unintended storage of sensitive documents.
        for file in files_to_delete:
            st.warning(f"Deleting uploaded file: {file.display_name}")
            client.files.delete(name=file.name)

# --- PHASE 2 CORE FUNCTION: QUALIFICATION REASONING ---
def run_qualification_analysis(extracted_data, selected_lender, selected_model):
    """
    Uses the extracted data and the selected guide to determine qualification.
    This function uses the Pro model for deeper reasoning. (Now temperaly use flash, because of quota/rate limit.)
    """

    # 1. Initialize Client (Picks up key from environment)
    try:
        client = genai.Client()
    except Exception as e:
        return {"error": f"Failed to initialize Gemini Client for Phase 2: {e}"}

    # 2. Load the Lender Guide (The RAG component - True PDF File Reading)
    # Search for a PDF first, then fallback to TXT
    GUIDE_PDF_PATH = os.path.join("knowledge_base", "guides", selected_lender, "guide.pdf")
    GUIDE_TXT_PATH = os.path.join("knowledge_base", "guides", selected_lender, "guide.txt")

    guide_content = ""
    guide_type = "TEXT" # Assume TXT unless PDF is found

    if os.path.exists(GUIDE_PDF_PATH):
        # Found a PDF, use the PDF extraction function
        guide_content = extract_text_from_pdf(GUIDE_PDF_PATH)
        guide_type = "PDF"
    elif os.path.exists(GUIDE_TXT_PATH):
        # Fallback to the TXT file if no PDF is present
        try:
            with open(GUIDE_TXT_PATH, 'r', encoding='utf-8') as f:
                guide_content = f.read()
        except Exception as e:
            guide_content = f"ERROR: Could not read guide.txt. Details: {e}"
            guide_type = "ERROR"
    else:
        guide_content = f"Error: No guide file (guide.pdf or guide.txt) found in knowledge_base/guides/{selected_lender}."
        guide_type = "ERROR"

    if guide_type == "ERROR":
        st.sidebar.error(guide_content)
    else:
        st.sidebar.success(f"Guide Loaded: {selected_lender} ({guide_type})")

    # 3. Construct the Reasoning Prompt - Prepend the actual content
    reasoning_prompt = f"""
    You are a Senior Mortgage Underwriter and AI Logic Engine.
    Your task is to determine the borrower's pre-qualification status based on the specific rules in the provided guide.

    A. UNDERWRITING GUIDE RULES (Extracted from {guide_type} document):
    {guide_content} 

    B. EXTRACTED BORROWER DATA: 
    {extracted_data}
    
    STEPS FOR ANALYSIS:
    1. CALCULATE DTI: (Total Monthly Debt + Max PITI from the Guide's % of Income) / Monthly Gross Income. The calculated DTI must not exceed the GUIDE's maximum DTI.
    2. CALCULATE LTV: Target Loan Amount / Estimated Property Value. The LTV must not exceed the GUIDE's maximum LTV.
    3. CHECK FICO: The Estimated FICO must meet or exceed the GUIDE's minimum FICO.
    4. DETERMINE QUALIFICATION: If all criteria are met based on the specific numbers and policies in the GUIDE, the borrower is QUALIFIED.

    Provide a final decision and a clear, bulleted justification (reasoning) based ONLY on the calculations and the provided guide content.

    Output ONLY a strictly valid JSON object adhering to this schema:
    """
    
    # Intended to Use the more powerful Pro model for complex calculations and reasoning
    # MODEL_TO_USE = "gemini-2.5-pro" if "Pro" in selected_model else "gemini-2.5-flash"
    # 3.5 TEMPORARY FALLBACK FOR QUOTA EXCEEDED ERROR (Step 24)(Quota and rate limit).
    # We are forcing the use of the Flash model to confirm the Qualification Logic works.
    MODEL_TO_USE = "gemini-2.5-flash"   # If we upgrade our quota, we can uncomment this conditional logic. Then the forcing would be lifted.

    # 4. Define the STRICT JSON Output Schema for the final result
    RESULT_SCHEMA = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "qualification_status": types.Schema(type=types.Type.STRING, enum=["QUALIFIED", "NOT_QUALIFIED", "PENDING_MISSING_DATA"]),
            "reasoning": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING), description="Bulleted list of criteria checks (DTI, LTV, FICO) and final determination."),
            "required_next_steps": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING), description="Specific actions the broker must take to proceed (e.g., 'Obtain 2024 tax returns', 'Reduce debt by $X').")
        }
    )

    contents = [
        reasoning_prompt      # The Instructions
    ]

    # 5. Call the Gemini Model (Pro model for complex logic)
    try:
        response = client.models.generate_content(
            model=MODEL_TO_USE,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=RESULT_SCHEMA,
            )
        )
        return response.text
    except APIError as e:
        return {"error": f"Gemini API Error (Phase 2): {e}"}
    except Exception as e:
        return {"error": f"An unexpected error occurred (Phase 2): {e}"}

# --- Streamlit Page Setup ---
st.set_page_config(page_title="PQ Assistant: AI Pre-Qualification", layout="wide")

# Check if the API Key is loaded
if not GEMINI_API_KEY:
    st.error("🚨 GEMINI_API_KEY not found. Please check your .env file.")
else:
    # 3. Application Title (Main Content)
    st.title("🧠 PQ Assistant: AI Mortgage Qualification Engine")
    st.markdown("---")

    # 4. STARTING THE SIDEBAR (The Control Panel)
    st.sidebar.image("https://i.imgur.com/83u6G7x.png") # Placeholder logo for PQ Assistant (A simple brain icon)
    st.sidebar.title("🛠️ Settings & Control")
    st.sidebar.markdown("---")

    # --- INITIALIZE VARIABLES FOR SCOPE SAFETY ---
    # Guarantee these variables exist as strings before the logic attempts to use them.
    selected_lender = "Fannie_Mae" # Default lender, as defined in Task 21.1
    selected_model = "Gemini 2.5 Pro (Accuracy/Depth)" # Default model
    input_mode = 'Upload Documents (PDF/Image)' # Default mode

    # --- Now the sidebar logic starts, which will overwrite these defaults


    # 5. Multi-Modal Input Interface
    st.markdown("## 📥 1. Input Borrower Data")
    st.markdown("---")

    input_mode = st.radio(
        "Choose the method to analyze the borrower's profile:",
        ('Upload Documents (PDF/Image)', 'Paste Narrative/Data', 'Use Structured Forms'), # <-- ADDED NEW OPTION
        index=0,
        horizontal=True
    )

    input_data = None
    
    # --- Conditional Input Widgets ---
    if input_mode == 'Upload Documents (PDF/Image)':
        uploaded_file = st.file_uploader(
            "Drag and Drop Bank Statement, Pay Stub, or Tax Return PDFs Here:",
            type=['pdf', 'jpg', 'png'],
            accept_multiple_files=False
        )
        if uploaded_file:
            input_data = uploaded_file
            st.info(f"File ready for analysis: **{uploaded_file.name}**")

    elif input_mode == 'Paste Narrative/Data':
        pasted_text = st.text_area(
            "Paste borrower story, financial notes, or form data here:",
            height=250,
            placeholder="e.g., 'Self-employed for 5 years. Monthly gross income is $12,000. Total monthly debts are $1,500. Target loan is $450,000.'"
        )
        if pasted_text:
            input_data = pasted_text
            st.info("Narrative text is ready for AI extraction.")

    elif input_mode == 'Use Structured Forms':
        st.info("Enter critical data manually. The AI will prioritize this input.")
        
        # Use Streamlit columns for a clean 3-column layout
        col_f1, col_f2, col_f3 = st.columns(3)
        
        # Capture form input as raw text (we'll treat it as a concise narrative)
        form_data_parts = []
        
        with col_f1:
            form_data_parts.append(st.text_input("1. Target Loan Amount ($)", value="400000"))
            form_data_parts.append(st.text_input("2. Estimated Property Value ($)", value="500000"))

        with col_f2:
            form_data_parts.append(st.text_input("3. Monthly Gross Income ($)", value="10000"))
            form_data_parts.append(st.text_input("4. Total Monthly Debt Payments ($)", value="1200"))
            
        with col_f3:
            form_data_parts.append(st.text_input("5. Estimated FICO Score", value="740"))
            form_data_parts.append(st.text_input("6. Estimated Monthly PITI ($)", value="1800"))
            
        # Combine the inputs into a single string for Phase 1 processing
        input_data = "Form Data: " + ", ".join([part for part in form_data_parts if part])
        if input_data and len(input_data) > 20: # Ensure input is substantial
             st.success("Structured data ready for AI extraction.")
        else:
            input_data = None # Clear input if nothing substantial was entered


    st.markdown("---")

    # The Analysis Button: This triggers Phase 2 (The AI Reasoning)
    if input_data is not None:
        if st.button("🚀 Run AI Prequalification Analysis"):

            # Start the main analysis process
            with st.spinner(f"AI Underwriter (Flash) is extracting data from input..."):
                
                # Call the core function
                json_response = extract_data_with_gemini(
                    input_mode, 
                    input_data, 
                    GEMINI_API_KEY
                )
            
            # ... (After Phase 1 extraction is successful and json_response exists)
    
            if json_response:
                st.subheader("✅ Extracted Variables (Phase 1 Output)")
                
                import json
                try:
                    extracted_data = json.loads(json_response)
                    st.session_state['extracted_data'] = extracted_data # Save for safety
                    st.json(extracted_data)
                except json.JSONDecodeError:
                    st.error("AI returned invalid JSON. Cannot proceed to Phase 2.")
                    st.stop() # Stop execution if JSON is invalid
                
                # --- PHASE 2: AI QUALIFICATION ---
                st.markdown("---")
                st.subheader("📊 2. AI Underwriting Decision (Phase 2)")
                
                # Safely get the model and lender name, defaulting to known string values if None
                model_name_for_spinner = 'Pro' if selected_model and 'Pro' in selected_model else 'Flash'
                lender_name_for_spinner = selected_lender if selected_lender else 'Selected Lender'


                # Run the powerful reasoning model
                # The spinner should display the model the user *chose*, even if we fall back to Flash for the API call.
                with st.spinner(f"AI Underwriter ({model_name_for_spinner}) is running qualification logic for {lender_name_for_spinner}..."):
                       
                    final_result_json = run_qualification_analysis(
                        extracted_data, 
                        selected_lender, # Passes the Fannie_Mae/Freddie_Mac selection
                        selected_model
                    )
                
                # Display Final Results
                if isinstance(final_result_json, str):
                    st.success("Qualification Analysis Complete!")
                    # Use columns to present results cleanly
                    try:
                        final_result = json.loads(final_result_json)

                        # Highlight the status based on the result
                        status = final_result.get("qualification_status", "UNKNOWN")
                        
                        # Use a large colored metric box for the main decision
                        if status == "QUALIFIED":
                            st.balloons()
                            st.metric(label="FINAL AI DECISION", value=status, delta="Meets all lender criteria", delta_color="normal")
                        elif status == "NOT_QUALIFIED":
                            st.metric(label="FINAL AI DECISION", value=status, delta="Fails one or more lender criteria", delta_color="inverse")
                        else:
                            st.metric(label="FINAL AI DECISION", value=status, delta="Needs more data", delta_color="off")
                            
                        st.markdown("---")
                        
                        # --- Detail Expanders for a Clean Look ---
                        
                        # 1. Detail the AI's Justification (Reasoning)
                        with st.expander("📝 View Detailed AI Reasoning"):
                            st.info(f"Analysis performed using **{selected_lender}** guide.")
                            for point in final_result.get("reasoning", ["No reasoning provided."]):
                                st.markdown(f"* {point}")

                        # 2. Broker Actions
                        with st.expander("🚨 Broker Actions Required"):
                            for action in final_result.get("required_next_steps", ["No further steps required."]):
                                st.markdown(f"* **ACTION:** {action}")
                                
                        # 3. Raw Data Debug (For debugging/transparency)
                        with st.expander("👁️ View Raw Extracted Data (Debug)"):
                            st.json(st.session_state.get('extracted_data', {}))
                            st.json(final_result)
                        
                    except json.JSONDecodeError:
                        st.error("AI returned invalid JSON for Phase 2 results.")
                        st.json({"Raw Output": final_result_json})
                elif isinstance(final_result_json, dict) and "error" in final_result_json:
                    st.error(f"Phase 2 Error: {final_result_json['error']}")
            else:
                st.error("Data extraction failed. Please check the logs/errors above.")

    # 6. Placeholder for Control Logic (Next Task)
    # --- Control Panel Logic: Model Selector ---
    st.sidebar.subheader("🧠 1. Select AI Model")
    selected_model = st.sidebar.radio(
        "Choose Model for Reasoning:",
        ["Gemini 2.5 Pro (Accuracy/Depth)", "Gemini 2.5 Flash (Speed/Cost)"],
        index=0 # Default to Pro for the best initial results
    )
    
    # --- Control Panel Logic: Lender Selector ---
    available_guides = get_lender_guides()

    # Assign a default string value before the sidebar logic starts
    selected_lender = "Fannie_Mae" # <-- Default if no selection is made yet

    if available_guides:
        st.sidebar.subheader("📜 2. Select Underwriting Guide")
        
        # CRITICAL: This assigns the selected value to 'selected_lender'
        selected_lender = st.sidebar.selectbox(
            "Which guide should the AI use?",
            available_guides
        )
    else:
        # CRITICAL: This ensures selected_lender is assigned a value if no guides are found.
        st.sidebar.warning("No guide folders found. Please add folders (e.g., 'Fannie_Mae') to knowledge_base/guides.")
        selected_lender = "DEFAULT_GUIDE" # Changed from None to a string to prevent crashes later
    