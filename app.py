import streamlit as st
import torch
from torch import nn
from torchvision.transforms import transforms
from PIL import Image

# ── Arsitektur model (sama persis dengan Colab) ──────────────────────────────
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1   = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1     = nn.BatchNorm2d(32)
        self.conv2   = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2     = nn.BatchNorm2d(64)
        self.conv3   = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3     = nn.BatchNorm2d(128)
        self.pooling = nn.MaxPool2d(2, 2)
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(0.4)
        self.flatten = nn.Flatten()
        self.linear  = nn.Linear(128 * 16 * 16, 256)
        self.output  = nn.Linear(256, 3)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pooling(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pooling(x)
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pooling(x)
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.relu(self.linear(x))
        x = self.dropout(x)
        x = self.output(x)
        return x

# ── Load model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = Net()
    model.load_state_dict(torch.load(
        'animal_classifier.pth',
        map_location='cpu',
        weights_only=True
    ))
    model.eval()
    return model

# ── Transform (sama dengan val/test di Colab) ─────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.ConvertImageDtype(torch.float),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

CLASSES = ['cat', 'dog', 'wild']
EMOJI   = {'cat': '🐱', 'dog': '🐶', 'wild': '🦁'}

# ── UI ────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Animal Classifier", page_icon="🐾")
st.title("🐾 Animal Face Classifier")
st.write("Upload gambar wajah hewan — kucing, anjing, atau hewan liar!")

uploaded_file = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Gambar yang diupload', width=300)

    with st.spinner('Menganalisis gambar...'):
        model = load_model()
        img_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = model(img_tensor)
            probs  = torch.softmax(output, dim=1)[0]
            pred   = torch.argmax(output, dim=1).item()

    predicted_class = CLASSES[pred]
    st.success(f"### Hasil: {EMOJI[predicted_class]} **{predicted_class.upper()}**")

    st.write("**Probabilitas tiap kelas:**")
    for i, cls in enumerate(CLASSES):
        prob_val = float(probs[i])
        st.progress(prob_val, text=f"{EMOJI[cls]} {cls}: {prob_val*100:.1f}%")