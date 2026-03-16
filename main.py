from fastapi import APIRouter, UploadFile, File, HTTPException, FastAPI
import io, torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image
from pathlib import Path
import uvicorn

app = FastAPI()

classes = {
    0: 'T-shirt/top',
    1: 'Trouser',
    2: 'Pullover',
    3: 'Dress',
    4: 'Coat',
    5: 'Sandal',
    6: 'Shirt',
    7: 'Sneaker',
    8: 'Bag',
    9: 'Ankle boot'
}


class CheckImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])


clothing_check_router = APIRouter()

BASE_DIR = Path(__file__).resolve().parent
model_path = BASE_DIR / "model (1).pth"

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = CheckImage()

if model_path.exists():
    model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

@clothing_check_router.post('/predict_clothes')
async def check_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        if not image_data:
            raise HTTPException(status_code=400, detail="No image provided")

        img = Image.open(io.BytesIO(image_data))
        image_tenso = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(image_tenso)
            pred = y_pred.argmax(dim=1).item()

        return {'Answer': classes[pred]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

app.include_router(clothing_check_router)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)