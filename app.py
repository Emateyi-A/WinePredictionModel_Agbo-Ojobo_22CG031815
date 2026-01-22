import streamlit as st
import torch
import torch.nn as nn
import pickle
import numpy as np


class WineModel(nn.Module):
    def __init__(self):
        super(WineModel, self).__init__()
        self.fc1 = nn.Linear(2, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 3)  # 3 classes
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


@st.cache_resource
def load_model_and_scaler():
    model = WineModel()
    model.load_state_dict(torch.load("model.pth"))
    model.eval()
    
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    
    return model, scaler


model, scaler = load_model_and_scaler()


st.title("A Wine Classification Prediction Model")
st.markdown("Please Enter the  wine properties to predict the wine class")

column_1, column_2 = st.columns(2)

with column_1:
    alcohol = st.number_input("The Alcohol Content (%)?", min_value=0.0, value=10.0, step=0.1)

with column_2:
    color = st.number_input("The Color Intensity?", min_value=0.0, value=5.0, step=0.1)

if st.button("Predict The Wine Class", use_container_width=True):
   
    in_data = np.array([[alcohol, color]])
    in_norma = scaler.transform(in_data)
    
  
    input_tensor = torch.FloatTensor(in_norma)
    with torch.no_grad():
        outputs = model(input_tensor)
        prediction = torch.argmax(outputs, dim=1).item()
        confidence = torch.softmax(outputs, dim=1)[0][prediction].item()
    
    
    st.markdown("---")
    column_1, column_2 = st.columns(2)
    
    with column_1:
        st.success(f"The Wine Class: {prediction + 1}**")
        st.write(f"The Confidence: {confidence*100:.2f}%")
    
    with column_2:
        st.metric("The Prediction Score", f"{confidence:.4f}")
