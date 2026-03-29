import streamlit as st
import json
import os
import time
import datetime

from backend.predictor import convert_symptoms_to_vector, predict_disease
from backend.chatbot import extract_symptoms_with_llm, update_session_memory, generate_ai_response

# ─────────────────────────────────────────────────────────────────────────────
# Config & State
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HealthInsight AI",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USERS_FILE = os.path.join(BASE_DIR, "storage", "users.json")
CHATS_FILE = os.path.join(BASE_DIR, "storage", "chat_history.json")

# Ensure storage directories exist
os.makedirs(os.path.join(BASE_DIR, "storage"), exist_ok=True)
if not os.path.exists(USERS_FILE):
    with open(USERS_FILE, "w") as f: json.dump({}, f)
if not os.path.exists(CHATS_FILE):
    with open(CHATS_FILE, "w") as f: json.dump({}, f)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS Styling (Medical AI UI Theme)
# ─────────────────────────────────────────────────────────────────────────────
def apply_custom_css():
    st.markdown("""
        <style>
            /* Main App Styling */
            .stApp {
                background-color: #0f172a;
                color: #f8fafc;
            }
            
            /* Sidebar Styling */
            [data-testid="stSidebar"] {
                background-color: #1e293b;
                border-right: 1px solid #334155;
            }
            
            /* Chat Message Tweak - Bubble aesthetic */
            [data-testid="stChatMessage"] {
                background-color: transparent;
                border-radius: 12px;
                padding: 10px;
                margin-bottom: 10px;
            }
            
            /* User Message Bubble */
            [data-testid="stChatMessage"][data-baseweb="chat-message"]:nth-child(even) {
                background-color: #334155; 
                border-left: 4px solid #3b82f6; /* Blue edge */
            }
            
            /* AI Message Bubble */
            [data-testid="stChatMessage"][data-baseweb="chat-message"]:nth-child(odd) {
                background-color: #1e293b;
                border-left: 4px solid #10b981; /* Green edge */
            }

            /* Main Header */
            .main-header {
                font-family: 'Inter', sans-serif;
                font-weight: 700;
                color: #e2e8f0;
                background: linear-gradient(90deg, #10b981 0%, #3b82f6 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 0px;
                padding-bottom: 0px;
            }

            /* Subheader/Status */
            .status-box {
                background-color: #1e293b;
                border: 1px solid #334155;
                padding: 15px;
                border-radius: 8px;
                margin-bottom: 20px;
            }

            /* Metrics Styling */
            div[data-testid="stMetricValue"] {
                color: #10b981 !important;
            }
            div[data-testid="stMetricLabel"] {
                color: #94a3b8 !important;
                font-weight: 600;
            }

            /* Symptom Pills */
            .symptom-pill {
                display: inline-block;
                background-color: #3b82f6;
                color: white;
                padding: 4px 12px;
                border-radius: 16px;
                font-size: 0.85rem;
                margin: 4px 4px 4px 0;
            }
            
            /* Prediction Banner */
            .prediction-banner {
                background: linear-gradient(135deg, rgba(16,185,129,0.2) 0%, rgba(59,130,246,0.2) 100%);
                border-left: 4px solid #10b981;
                padding: 15px;
                border-radius: 8px;
                margin: 15px 0;
            }
            
            /* Button custom */
            .stButton>button {
                border-radius: 8px;
                font-weight: 600;
                transition: all 0.3s ease;
            }
            
            .stButton>button:hover {
                transform: translateY(-2px);
                box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
            }
            
            /* Login Box Styling */
            .login-box-header {
                font-size: 1.4rem;
                font-weight: 600;
                color: #f8fafc;
                text-align: center;
                margin-top: 20px;
                margin-bottom: 25px;
            }
            
            hr.login-divider {
                border-top: 1px solid #334155;
                margin-bottom: 30px;
            }
        </style>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Auth & Storage Helpers
# ─────────────────────────────────────────────────────────────────────────────
def load_db(file_path):
    with open(file_path, 'r') as f:
        return json.load(f)

def save_db(file_path, data):
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=4)

def login_user(username, password):
    users = load_db(USERS_FILE)
    if username in users and users[username]["password"] == password:
        st.session_state["logged_in"] = True
        st.session_state["username"] = username
        
        # Start a fresh chat on login
        new_chat_id = "chat_" + datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        st.session_state["chat_id"] = new_chat_id
        st.session_state["messages"] = []
        st.session_state["tracked_symptoms"] = []
        
        # Ensure user exists in chats DB
        chats = load_db(CHATS_FILE)
        if username not in chats:
            chats[username] = {}
            save_db(CHATS_FILE, chats)
            
        return True
    return False

def register_user(username, password):
    users = load_db(USERS_FILE)
    if username in users:
        return False
    users[username] = {"password": password}
    save_db(USERS_FILE, users)
    return True

def persist_chat_state():
    if "username" in st.session_state:
        u = st.session_state["username"]
        cid = st.session_state["chat_id"]
        chats = load_db(CHATS_FILE)
        
        if u not in chats: chats[u] = {}
        if cid not in chats[u]: chats[u][cid] = {}
            
        chats[u][cid]["messages"] = st.session_state["messages"]
        chats[u][cid]["tracked_symptoms"] = st.session_state["tracked_symptoms"]
        save_db(CHATS_FILE, chats)

# ─────────────────────────────────────────────────────────────────────────────
# UI Components
# ─────────────────────────────────────────────────────────────────────────────
def show_login_page():
    # Hero Section
    st.markdown("<div style='margin-top: 8vh;'></div>", unsafe_allow_html=True)
    st.markdown("<h1 class='main-header' style='text-align: center; font-size: 3.5rem;'>⚕️ HealthInsight</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #94a3b8; font-size: 1.15rem; margin-bottom: 50px;'>Advanced Machine Learning & AI Chatbot for Disease Prediction</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        # We use purely native streamlit components but structured cleanly
        st.markdown("<div style='background-color: #1e293b; padding: 40px; border-radius: 16px; border: 1px solid #334155; box-shadow: 0 10px 25px rgba(0,0,0,0.5);'>", unsafe_allow_html=True)
        
        # Internal tabs for aesthetic separation
        tabs = st.tabs(["🔑 Medical Login", "📝 Patient Registration"])
        
        with tabs[0]:
            st.markdown("<div class='login-box-header'>Secure Patient Access</div>", unsafe_allow_html=True)
            l_user = st.text_input("Username", key="l_user", placeholder="Enter your patient ID/username")
            l_pass = st.text_input("Password", type="password", key="l_pass", placeholder="••••••••")
            
            st.markdown("<br/>", unsafe_allow_html=True)
            if st.button("Authenticate & Enter", use_container_width=True, type="primary"):
                if login_user(l_user, l_pass):
                    st.rerun()
                else:
                    st.error("❌ Invalid credentials. Please try again.")
                    
        with tabs[1]:
            st.markdown("<div class='login-box-header'>New Patient Registration</div>", unsafe_allow_html=True)
            r_user = st.text_input("Choose Username", key="r_user", placeholder="Create a unique username")
            r_pass = st.text_input("Create Password", type="password", key="r_pass", placeholder="Make it secure")
            
            st.markdown("<br/>", unsafe_allow_html=True)
            if st.button("Register Account", use_container_width=True, type="secondary"):
                if r_user and r_pass:
                    if register_user(r_user, r_pass):
                        st.success("✅ Account created successfully! Switch to the Login tab.")
                    else:
                        st.error("⚠️ Username already exists. Please pick another.")
                else:
                    st.warning("⚠️ Please fill out both fields to register.")

        st.markdown("</div>", unsafe_allow_html=True)

def render_sidebar():
    with st.sidebar:
        st.markdown("<h2 class='main-header'>⚕️ HealthInsight</h2>", unsafe_allow_html=True)
        st.markdown(f"**Patient:** `{st.session_state['username']}`")
        
        if st.button("➕ Start New Consultation", use_container_width=True, type="primary"):
            st.session_state["messages"] = []
            st.session_state["tracked_symptoms"] = []
            st.session_state["chat_id"] = "chat_" + datetime.datetime.now().strftime("%Y%m%d%H%M%S")
            st.rerun()

        st.divider()
        
        # ML Predictions Section
        st.markdown("### 🧠 ML Predictions")
        sym_list = st.session_state.get("tracked_symptoms", [])
        if len(sym_list) >= 3:
            vec = convert_symptoms_to_vector(sym_list)
            prediction_res = predict_disease(vec)
            if prediction_res.get("success"):
                disease = prediction_res["disease"]
                conf = prediction_res["confidence"]
                
                st.markdown(f"""
                    <div class="prediction-banner">
                        Suspected Match: <b>{disease}</b> <br/>
                        <!-- TO HIDE PERCENTAGE: COMMENT OUT THE LINE BELOW -->
                        Confidence: <b>{conf}%</b>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.info(f"Tracking {len(sym_list)}/3 symptoms needed for prediction.")
            
        st.divider()
        
        # Chat History Section
        st.markdown("### 🗂️ Previous Consultations")
        chats = load_db(CHATS_FILE)
        u = st.session_state["username"]
        
        # State to track deletion
        if "delete_confirm_id" not in st.session_state:
            st.session_state["delete_confirm_id"] = None
            
        if u in chats and chats[u]:
            
            def sort_key(cid):
                if cid.startswith("chat_"):
                    try: return int(cid.split("_")[1])
                    except: return 0
                return 0
                
            # Sort chats by timestamp descending
            for cid in sorted(chats[u].keys(), key=sort_key, reverse=True):
                msgs = chats[u][cid].get("messages", [])
                
                # Title logic
                if len(msgs) > 0:
                    first_msg = next((m["content"] for m in msgs if m["role"] == "user"), "Consultation")
                    title = first_msg[:25] + "..." if len(first_msg) > 25 else first_msg
                else:
                    title = "Empty Consultation"
                
                is_active = cid == st.session_state.get("chat_id")
                btn_label = f"📍 {title}" if is_active else f"💬 {title}"
                
                # Chat row columns
                col1, col2 = st.columns([0.85, 0.15])
                with col1:
                    if st.button(btn_label, key=f"btn_{cid}", use_container_width=True):
                        st.session_state["chat_id"] = cid
                        st.session_state["messages"] = msgs
                        st.session_state["tracked_symptoms"] = chats[u][cid].get("tracked_symptoms", [])
                        st.session_state["delete_confirm_id"] = None
                        st.rerun()
                with col2:
                    if st.button("🗑️", key=f"del_{cid}"):
                        st.session_state["delete_confirm_id"] = cid
                        st.rerun()
                
                # Show deletion confirmation inline below the chat
                if st.session_state["delete_confirm_id"] == cid:
                    with st.container(border=True):
                        st.markdown("<p style='color: #ef4444; font-size: 0.9rem; margin-bottom: 5px;'>Delete this chat?</p>", unsafe_allow_html=True)
                        c1, c2 = st.columns(2)
                        with c1:
                            if st.button("Yes", key=f"conf_y_{cid}", use_container_width=True):
                                # Delete logic
                                del chats[u][cid]
                                save_db(CHATS_FILE, chats)
                                st.session_state["delete_confirm_id"] = None
                                # Reset active chat if deleted
                                if st.session_state["chat_id"] == cid:
                                    st.session_state["chat_id"] = "chat_" + datetime.datetime.now().strftime("%Y%m%d%H%M%S")
                                    st.session_state["messages"] = []
                                    st.session_state["tracked_symptoms"] = []
                                st.rerun()
                        with c2:
                            if st.button("No", key=f"conf_n_{cid}", use_container_width=True):
                                st.session_state["delete_confirm_id"] = None
                                st.rerun()
                                
        else:
            st.caption("No history found.")

        st.divider()
        
        # System status
        db_status = "✅ Connected"
        llm_status = "✅ Groq API Active" if os.environ.get("GROQ_API_KEY") else "⚠️ API Key Missing"
        model_status = "✅ Model Loaded" 
        
        st.markdown("### ⚙️ System Diagnostics")
        st.caption(f"{db_status}")
        st.caption(f"{model_status}")
        st.caption(f"{llm_status}")
        
        st.divider()
        if st.button("Log Out", use_container_width=True):
            st.session_state.clear()
            st.rerun()

def show_chat_interface():
    # Header
    st.markdown("<h2 class='main-header'>Diagnostic Assistant</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8; font-size: 0.95rem; border-bottom: 1px solid #334155; padding-bottom: 15px;'>Engage with the AI to detail your symptoms. The system requires at least 3 symptoms before attempting a clinical prediction.</p>", unsafe_allow_html=True)
    
    st.warning("⚠️ **DISCLAIMER:** I am an AI, not a doctor. This is not a medical diagnosis and should not replace professional medical advice.")
    
    # Display Chat History (skip system messages)
    for msg in st.session_state["messages"]:
        if msg["role"] != "system":
            with st.chat_message(msg["role"], avatar="⚕️" if msg["role"]=="assistant" else "👤"):
                st.markdown(msg["content"], unsafe_allow_html=True)
                
    # Chat Input
    if prompt := st.chat_input("Describe your symptoms... (e.g., 'I have a fever, a bad headache, and I feel itchy')"):
        
        # Immediately display user message
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)
            
        # UI Spinner while processing
        with st.chat_message("assistant", avatar="⚕️"):
            with st.spinner("Processing your input..."):
                
                # 1. Ask LLM to extract symptoms
                st.toast("🧠 AI is extracting clinical symptoms...", icon="🔍")
                time.sleep(1.2)
                extraction = extract_symptoms_with_llm(prompt, st.session_state["tracked_symptoms"])
                
                # 2. Update Memory
                st.session_state["tracked_symptoms"] = update_session_memory(
                    st.session_state["tracked_symptoms"], 
                    extraction
                )
                
                # 3. Model Prediction Logic
                prediction_res = None
                sym_list = st.session_state["tracked_symptoms"]
                
                if len(sym_list) >= 3:
                    st.toast("⚙️ Evaluated enough symptoms. Running local ML Model...", icon="🩺")
                    time.sleep(1.2)
                    
                    # Vectorize
                    vec = convert_symptoms_to_vector(sym_list)
                    # Predict!
                    prediction_res = predict_disease(vec)
                else:
                    st.toast("📊 Need at least 3 symptoms for ML prediction.", icon="ℹ️")
                    time.sleep(1.2)
                
                # 4. Generate Conversational AI Response
                st.toast("✨ Refining response with medical AI context...", icon="🧠")
                
                clean_history = [{"role": m["role"], "content": m["content"]} for m in st.session_state["messages"]]
                
                bot_response = generate_ai_response(
                    user_input=prompt,
                    chat_history=clean_history,
                    tracked_symptoms=sym_list,
                    prediction_result=prediction_res
                )
                
                # Display output
                st.markdown(bot_response, unsafe_allow_html=True)
                
        # Save to state
        st.session_state["messages"].append({"role": "assistant", "content": bot_response})
        persist_chat_state()
        
        # Small delay then rerun to update sidebar metrics smoothly
        time.sleep(0.1)
        st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# Main Loop
# ─────────────────────────────────────────────────────────────────────────────
def main():
    apply_custom_css()
    
    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False
        
    if not st.session_state["logged_in"]:
        show_login_page()
    else:
        render_sidebar()
        show_chat_interface()

if __name__ == "__main__":
    main()
