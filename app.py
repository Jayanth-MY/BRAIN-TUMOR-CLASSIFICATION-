import streamlit as st
import torch
import timm
from torchvision import transforms
from PIL import Image

# ---- Load Model ----
@st.cache_resource
def load_model():
    model = timm.create_model(
        'swin_tiny_patch4_window7_224',
        pretrained=False,
        num_classes=4
    )
    #model.load_state_dict(torch.load("D:\BrainTumorClassification\Brain_Tumor_app\final_swin_model2.pth", map_location=torch.device('cpu')))
    torch.load(r"D:/BrainTumorClassification/best_swin_model2.pth", 
           map_location=torch.device('cpu'))
    model.eval()
    return model

model = load_model()

# ---- Class Names (keep same order as training) ----
classes = ['glioma', 'meningioma', 'notumor', 'pituitary']

# # ---- IMPORTANT: MATCH TRAINING TRANSFORM ----
# transform = transforms.Compose([
#     transforms.ToTensor()   # ONLY this (same as training)
# ])

transform = transforms.Compose([
    transforms.Resize((224, 224)),  # only if needed
    transforms.ToTensor()
])

# ---- UI ----
st.title("🧠 Brain Tumor Classification")
st.write("Upload MRI scan to predict tumor type")

uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')

    st.image(image, caption="Uploaded MRI", use_column_width=True)

    # Apply SAME preprocessing as training
    img = transform(image).unsqueeze(0)

    # Prediction
    with torch.no_grad():
        output = model(img)
        probs = torch.nn.functional.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()

    # Results
    st.success(f"Prediction: {classes[pred]}")
    st.write(f"Confidence: {probs[0][pred]*100:.2f}%")

    # Show all probabilities
    st.subheader("All Class Probabilities")
    for i, cls in enumerate(classes):
        st.write(f"{cls}: {probs[0][i]*100:.2f}%")