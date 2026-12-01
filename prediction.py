import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image, UnidentifiedImageError
from tkinter import Tk, filedialog, messagebox
from torchvision import transforms
from transformers import CLIPModel, CLIPTokenizer

MODEL_PATH = os.path.abspath(
    "date_palm_clip_multimodal/best_clip_multimodal.pth"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 224

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

MIN_RELATIVE_SCORE = 0.50

print("Device:", DEVICE)

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Model checkpoint not found:\n{MODEL_PATH}\n\n"
        "Check MODEL_PATH and the location of your saved model."
    )

try:
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
except (TypeError, RuntimeError):
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

model_name = checkpoint["model_name"]
class_names = checkpoint["class_names"]
class_descriptions = checkpoint["class_descriptions"]

class CLIPDatePalmClassifier(nn.Module):

    def __init__(self, pretrained_model_name):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(
            pretrained_model_name
        )

    def forward(self, pixel_values, input_ids, attention_mask):

        image_features = self.clip.get_image_features(
            pixel_values=pixel_values
        )

        text_features = self.clip.get_text_features(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        image_features = nn.functional.normalize(
            image_features, p=2, dim=-1
        )

        text_features = nn.functional.normalize(
            text_features, p=2, dim=-1
        )

        similarity = image_features @ text_features.T

        logits = self.clip.logit_scale.exp() * similarity

        return logits


model = CLIPDatePalmClassifier(model_name).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Trained CLIP model loaded successfully.")
print("Number of classes:", len(class_names))
print("Classes:", class_names)

tokenizer = CLIPTokenizer.from_pretrained(model_name)

ordered_descriptions = [
    class_descriptions[name] for name in class_names
]

text_inputs = tokenizer(
    ordered_descriptions,
    padding="max_length",
    truncation=True,
    max_length=77,
    return_tensors="pt"
)

text_input_ids = text_inputs["input_ids"].to(DEVICE)
text_attention_mask = text_inputs["attention_mask"].to(DEVICE)

eval_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=CLIP_MEAN,
        std=CLIP_STD
    )
])

def select_image():

    root = Tk()
    root.withdraw()

    root.attributes("-topmost", True)

    image_path = filedialog.askopenfilename(
        parent=root,
        title="Select a date palm leaf image",
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
            ("All files", "*.*")
        ]
    )

    root.destroy()

    return image_path

def predict_image(image_path, top_k=3):

    if not image_path:
        print("No image was selected.")
        return

    try:
        with Image.open(image_path) as img:
            original_image = img.convert("RGB")

    except (OSError, UnidentifiedImageError) as error:
        messagebox.showerror(
            "Image error",
            f"The selected file could not be opened:\n{error}"
        )
        return

    image_tensor = eval_transform(
        original_image
    ).unsqueeze(0).to(DEVICE)
    with torch.no_grad():

        logits = model(
            pixel_values=image_tensor,
            input_ids=text_input_ids,
            attention_mask=text_attention_mask
        )

        scores = torch.softmax(logits, dim=1)[0]

        top_k = min(top_k, len(class_names))

        top_scores, top_indices = torch.topk(
            scores, k=top_k
        )

    predicted_index = top_indices[0].item()
    predicted_class = class_names[predicted_index]
    relative_score = scores[predicted_index].item()

    def normalize_name(name):
        return " ".join(
            name.lower()
            .replace("_", " ")
            .replace("-", " ")
            .split()
        )

    healthy_classes = {
        normalize_name(name)
        for name in class_names
        if normalize_name(name) in {
            "healthy",
            "healthy leaf",
            "healthy date palm",
            "healthy date palm leaf"
        }
    }

    is_healthy = normalize_name(predicted_class) in healthy_classes

    if is_healthy:
        status = "SAIN"
        result_message = (
            "Le modèle prédit que la feuille est saine."
        )
    else:
        status = "MALADE"
        result_message = (
            "Le modèle prédit une maladie ou une anomalie."
        )

    low_score_warning = relative_score < MIN_RELATIVE_SCORE

    print("\n" + "=" * 55)
    print("DATE PALM LEAF ANALYSIS")
    print("=" * 55)

    print("Selected image:", image_path)
    print("Predicted class:", predicted_class)
    print("Health status:", status)
    print(f"Relative score: {relative_score * 100:.2f}%")

    if not is_healthy:
        print(
            "Predicted disease / condition:",
            predicted_class
        )

    print(
        "Description:",
        class_descriptions[predicted_class]
    )

    if low_score_warning:
        print(
            "\nWARNING: The highest relative score is low. "
            "The prediction should be treated with caution."
        )

    print("\nTop predictions:")

    for score, index in zip(
        top_scores.tolist(),
        top_indices.tolist()
    ):
        class_name = class_names[index]
        print(
            f"- {class_name}: {score * 100:.2f}%"
        )

    print("=" * 55)

    plt.figure(figsize=(9, 7))
    plt.imshow(original_image)
    plt.axis("off")

    if is_healthy:
        title = (
            f"Predicted status: HEALTHY\n"
            f"Relative score: {relative_score * 100:.2f}%"
        )
    else:
        title = (
            f"Predicted status: DISEASED / ABNORMAL\n"
            f"Predicted class: {predicted_class}\n"
            f"Relative score: {relative_score * 100:.2f}%"
        )

    if low_score_warning:
        title += "\nLow relative score - verify the result"

    plt.title(title)
    plt.tight_layout()
    plt.show()

    return {
        "status": status,
        "predicted_class": predicted_class,
        "relative_score": relative_score,
        "description": class_descriptions[predicted_class],
        "top_predictions": [
            {
                "class": class_names[index],
                "relative_score": score
            }
            for score, index in zip(
                top_scores.tolist(),
                top_indices.tolist()
            )
        ]
    }


if __name__ == "__main__":

    print("\nSelect a date palm leaf image from your computer.")

    image_path = select_image()

    if image_path:
        predict_image(image_path, top_k=3)
    else:
        print("Image selection cancelled.")

    print("\nPrediction program finished.")
