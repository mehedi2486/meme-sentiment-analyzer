import streamlit as st
import torch
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

# Page config
st.set_page_config(
    page_title="Multimodal Meme Sentiment Analyzer",
    page_icon="🎭",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        text-align: center;
    }
    .safe {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border: 3px solid #28a745;
    }
    .hateful {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border: 3px solid #dc3545;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🎭 Multimodal Meme Sentiment Analyzer</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center;color:#666;">AI-powered meme analysis using <b>CLIP</b> + <b>RoBERTa</b></p>', unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_models():
    from transformers import pipeline, CLIPProcessor, CLIPModel
    
    device = 0 if torch.cuda.is_available() else -1
    
    sentiment = pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        device=device
    )
    
    hate = pipeline(
        "text-classification",
        model="facebook/roberta-hate-speech-dynabench-r4-target",
        device=device
    )
    
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    
    return {"sentiment": sentiment, "hate": hate, "clip_model": clip_model, "clip_processor": clip_processor}

# Sidebar
with st.sidebar:
    st. header("🔬 About")
    st.markdown("""
    **Multimodal Analysis Using:**
    - 🖼️ CLIP (Image)
    - 📝 RoBERTa (Text)
    - 🔗 Multimodal Fusion
    
    ---
    **Dataset:**
    - Memotion 7K
    - Hateful Memes
    
    ---
    **Author:** Mehedi Hasan
    """)

# Load models
with st.spinner("🔄 Loading AI models..."):
    try:
        models = load_models()
        models_loaded = True
        st.sidebar.success("✅ Models loaded!")
    except Exception as e: 
        models_loaded = False
        st. sidebar.error(f"❌ {e}")

if models_loaded:
    st.markdown("---")
    
    col1, col2 = st. columns(2)
    
    with col1:
        st. subheader("🖼️ Upload Meme Image")
        uploaded_file = st.file_uploader("Choose image", type=["jpg", "jpeg", "png", "webp"])
        
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Meme", use_column_width=True)
        else:
            st.info("👆 Upload a meme image")
    
    with col2:
        st.subheader("📝 Enter Meme Text")
        text_input = st.text_area("Meme text:", height=120, placeholder="Enter text from the meme...")
        
        st.markdown("**Examples:**")
        c1, c2 = st. columns(2)
        with c1:
            if st.button("😊 Safe"):
                text_input = "When your code finally works!"
                st.rerun()
        with c2:
            if st.button("😠 Hateful"):
                text_input = "I hate these people so much"
                st.rerun()
    
    # Analyze
    st.markdown("---")
    
    if st.button("🚀 ANALYZE MEME", type="primary", use_container_width=True):
        if not text_input: 
            st.warning("⚠️ Enter meme text!")
        else:
            with st.spinner("🔄 Analyzing..."):
                # Text analysis
                sentiment_result = models["sentiment"](text_input)[0]
                hate_result = models["hate"](text_input)[0]
                
                # Image analysis
                image_analysis = None
                if uploaded_file:
                    image = Image.open(uploaded_file).convert("RGB")
                    descriptions = ["a hateful meme", "a funny meme", "a positive meme", "a negative meme"]
                    inputs = models["clip_processor"](text=descriptions, images=image, return_tensors="pt", padding=True)
                    with torch.no_grad():
                        outputs = models["clip_model"](**inputs)
                        probs = torch.softmax(outputs.logits_per_image, dim=1)[0].cpu().numpy()
                    image_analysis = list(zip(descriptions, probs))
                    image_analysis.sort(key=lambda x: x[1], reverse=True)
            
            # Results
            st.markdown("---")
            st.subheader("🎯 Results")
            
            r1, r2 = st. columns(2)
            
            with r1:
                st. markdown("### Input")
                if uploaded_file:
                    st.image(Image.open(uploaded_file), width=200)
                st.write(f"**Text:** {text_input}")
            
            with r2:
                st.markdown("### Prediction")
                
                is_hateful = "hate" in hate_result["label"].lower() and hate_result["score"] > 0.5
                if image_analysis:
                    if image_analysis[0][0] == "a hateful meme" and image_analysis[0][1] > 0.4:
                        is_hateful = True
                
                if is_hateful:
                    st.markdown("""<div class="prediction-box hateful">
                        <h1>🚫</h1><h2>HATEFUL CONTENT</h2>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown("""<div class="prediction-box safe">
                        <h1>✅</h1><h2>SAFE CONTENT</h2>
                    </div>""", unsafe_allow_html=True)
            
            # Scores
            st.markdown("---")
            st.subheader("📊 Detailed Scores")
            
            s1, s2, s3 = st.columns(3)
            with s1:
                st.metric("Sentiment", sentiment_result["label"], f"{sentiment_result['score']*100:.1f}%")
            with s2:
                st.metric("Hate Speech", hate_result["label"], f"{hate_result['score']*100:.1f}%")
            with s3:
                if image_analysis:
                    st.metric("Image", image_analysis[0][0][:15], f"{image_analysis[0][1]*100:.1f}%")
                else:
                    st.metric("Image", "No image", "-")
            
            # Explanation
            st.markdown("---")
            st.subheader("💡 Explanation")
            st.info(f"""
            **Text Analysis:**
            - Sentiment: {sentiment_result['label']} ({sentiment_result['score']*100:.1f}%)
            - Hate:  {hate_result['label']} ({hate_result['score']*100:.1f}%)
            
            **Image:** {image_analysis[0][0] if image_analysis else 'Not uploaded'}
            
            **Result:** {'Potentially hateful' if is_hateful else 'Safe content'}
            """)

# Footer
st.markdown("---")
st.markdown("""<div style="text-align: center;padding:1rem;background:#f5f5f5;border-radius:10px;">
    <h4>🎓 Final Defense Project</h4>
    <p>Multimodal Meme Sentiment Analysis</p>
    <p style="color:#888;">Built with Streamlit, PyTorch & Hugging Face | © 2024 Mehedi Hasan</p>
</div>""", unsafe_allow_html=True)
