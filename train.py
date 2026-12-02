import os  
import json  
import random  
import re
from collections import defaultdict  

import numpy as np  
import torch  
import torch.nn as nn  
import torch.optim as optim  
import matplotlib.pyplot as plt  

from PIL import Image  
from torch.utils.data import Dataset, DataLoader  
from torchvision import transforms  

from transformers import CLIPModel, CLIPTokenizer  

from sklearn.metrics import classification_report  
from sklearn.metrics import confusion_matrix  
from sklearn.metrics import ConfusionMatrixDisplay  



#data_dir = r"F:\DatesPalmDiseases\dataset"  
data_dir = "/content/drive/MyDrive/Suivi_de_thèse/Code/dataset"

output_dir = os.path.abspath("date_palm_clip_multimodal")  
os.makedirs(output_dir, exist_ok=True)  

best_model_path = os.path.join(output_dir, "best_clip_multimodal.pth")  
class_names_path = os.path.join(output_dir, "date_palm_classes.json")  
descriptions_path = os.path.join(output_dir, "date_palm_descriptions.json")  

model_name = "openai/clip-vit-base-patch32"  

num_epochs = 50  
batch_size_train = 32  
batch_size_eval = 64  

learning_rate = 1e-5  
early_stopping_patience = 6  
random_seed = 42  

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  
print("Device:", device)  



random.seed(random_seed)  
np.random.seed(random_seed)  
torch.manual_seed(random_seed)  

if torch.cuda.is_available():  
    torch.cuda.manual_seed_all(random_seed)  

torch.backends.cudnn.deterministic = True  
torch.backends.cudnn.benchmark = False  



if not os.path.isdir(data_dir):  
    raise FileNotFoundError(f"Dataset directory not found: {data_dir}")  

image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")  

raw_dir = os.path.join(data_dir, "Raw")  
processed_dir = os.path.join(data_dir, "Processed")  

for folder in [raw_dir, processed_dir]:  
    if not os.path.isdir(folder):  
        raise FileNotFoundError(f"Required folder not found: {folder}")  



def get_class_folders(folder):
    return {
        name for name in os.listdir(folder)  
        if os.path.isdir(os.path.join(folder, name))  
    }


raw_classes = get_class_folders(raw_dir)  
processed_classes = get_class_folders(processed_dir)  

if raw_classes != processed_classes:  
    raise ValueError(  
        "The class folders inside Raw and Processed do not match.\n"
        f"Only in Raw: {sorted(raw_classes - processed_classes)}\n"
        f"Only in Processed: {sorted(processed_classes - raw_classes)}"
    )

class_names = sorted(raw_classes)  
num_classes = len(class_names)  

if num_classes != 9:  
    raise ValueError(f"Expected 9 classes, but found {num_classes}: {class_names}")  

class_to_idx = {  
    class_name: idx  
    for idx, class_name in enumerate(class_names)  
}

class_to_samples = defaultdict(list)  

for source_folder in [raw_dir, processed_dir]:  
    for class_name in class_names:  
        class_path = os.path.join(source_folder, class_name)  

        for root, _, files in os.walk(class_path):  
            for filename in files:  
                if filename.lower().endswith(image_extensions):  
                    path = os.path.join(root, filename)  
                    class_to_samples[class_name].append(path)  

print("\n========== DATASET INFORMATION ==========")  
print("Classes:", class_names)  

for class_name in class_names:  
    print(f"{class_name}: {len(class_to_samples[class_name])} images")  

if any(len(class_to_samples[c]) < 3 for c in class_names):  
    raise ValueError("Every class must contain at least 3 images.")  




def normalize_class_name(name):
    name = re.sub(r"^\d+\.\s*", "", name)
    return " ".join(
        name.lower()  
        .replace("_", " ")  
        .replace("-", " ")  
        .split()  
    )



description_templates = {
    "healthy sample": (
        "A healthy date palm leaf with normal green coloration "
        "and no visible disease symptoms."
    ),

    "healthy": (
        "A healthy date palm leaf with normal green coloration "
        "and no visible disease symptoms."
    ),

    "potassium deficiency": (
        "A date palm leaf showing potassium deficiency, "
        "with yellowing or drying along the leaf edges "
        "and possible leaf-tip necrosis."
    ),

    "manganese deficiency": (
        "A date palm leaf showing manganese deficiency, "
        "with abnormal leaf coloration and possible "
        "chlorotic or necrotic areas."
    ),

    "magnesium deficiency": (
        "A date palm leaf showing magnesium deficiency, "
        "with yellowing or discoloration of leaf tissue."
    ),

    "black scorch": (
        "A date palm leaf affected by black scorch disease, "
        "with dark, blackened or scorched plant tissue."
    ),

    "leaf spots": (
        "A date palm leaf affected by leaf spot disease, "
        "showing visible spots or lesions on the leaf surface."
    ),

    "fusarium wilt": (
        "A date palm leaf showing symptoms associated "
        "with Fusarium wilt, including drying, discoloration "
        "or wilting of the affected frond."
    ),

    "rachis blight": (
        "A date palm leaf affected by rachis blight, "
        "with lesions or necrotic tissue along the leaf rachis."
    ),

    "parlatoria blanchardi": (
        "A date palm leaf infested by Parlatoria blanchardi, "
        "the date palm scale insect, with visible scale insects "
        "or signs of infestation."
    )
}

class_descriptions = {}  

for class_name in class_names:  
    normalized_name = normalize_class_name(class_name)  

    if normalized_name in description_templates:  
        description = description_templates[normalized_name]  
    else:  
        description = (
            f"A date palm leaf showing symptoms of {class_name}, "
            "a condition affecting date palm leaves."
        )  

    class_descriptions[class_name] = description  

print("\n========== TEXTUAL DESCRIPTIONS ==========")  

for class_name in class_names:  
    print(f"\nClass: {class_name}")  
    print(f"Description: {class_descriptions[class_name]}")  



with open(descriptions_path, "w", encoding="utf-8") as file:  
    json.dump(class_descriptions, file, ensure_ascii=False, indent=4)  



train_samples = []  
val_samples = []  
test_samples = []  

for class_name in class_names:  
    samples = class_to_samples[class_name].copy()  

    class_seed = random_seed + class_to_idx[class_name]  
    random.Random(class_seed).shuffle(samples)  

    n = len(samples)  
    n_train = int(0.80 * n)  
    n_val = int(0.10 * n)  

    n_train = max(1, n_train)  
    n_val = max(1, n_val)  

    if n_train + n_val >= n:  
        n_train = n - 2  
        n_val = 1  

    label = class_to_idx[class_name]  

    train_samples.extend([  
        (path, label) for path in samples[:n_train]
    ])

    val_samples.extend([  
        (path, label)
        for path in samples[n_train:n_train + n_val]
    ])

    test_samples.extend([  
        (path, label)
        for path in samples[n_train + n_val:]
    ])

random.Random(random_seed).shuffle(train_samples)  
random.Random(random_seed + 1).shuffle(val_samples)  
random.Random(random_seed + 2).shuffle(test_samples)  

print("\nTraining images:", len(train_samples))  
print("Validation images:", len(val_samples))  
print("Testing images:", len(test_samples))  



tokenizer = CLIPTokenizer.from_pretrained(model_name)  

CLIP_IMAGE_SIZE = 224  
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)  
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)  

eval_transform = transforms.Compose([  
    transforms.Resize(224),  
    transforms.CenterCrop(CLIP_IMAGE_SIZE),  
    transforms.ToTensor(),  
    transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)  
])

train_transform = transforms.Compose([  
    transforms.RandomResizedCrop(CLIP_IMAGE_SIZE, scale=(0.8, 1.0)),  
    transforms.RandomHorizontalFlip(p=0.5),  
    transforms.ToTensor(),  
    transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)  
])



ordered_descriptions = [  
    class_descriptions[class_name] for class_name in class_names
]

text_inputs = tokenizer(  
    ordered_descriptions,  
    padding="max_length",  
    truncation=True,  
    max_length=77,  
    return_tensors="pt"  
)

text_input_ids = text_inputs["input_ids"].to(device)  
text_attention_mask = text_inputs["attention_mask"].to(device)  

print("\nTokenized descriptions:", text_input_ids.shape)  



class DatePalmDataset(Dataset):  

    def __init__(self, samples, transform=None):  
        self.samples = samples  
        self.transform = transform  

    def __len__(self):  
        return len(self.samples)  

    def __getitem__(self, index):  
        image_path, label = self.samples[index]  

        with Image.open(image_path) as img:  
            image = img.convert("RGB")  

        if self.transform is not None:  
            image = self.transform(image)  

        return image, label  


train_dataset = DatePalmDataset(train_samples, transform=train_transform)  
val_dataset = DatePalmDataset(val_samples, transform=eval_transform)  
test_dataset = DatePalmDataset(test_samples, transform=eval_transform)  



train_loader = DataLoader(  
    train_dataset,  
    batch_size=batch_size_train,  
    shuffle=True,  
    generator=torch.Generator().manual_seed(random_seed),  
    num_workers=0  
)

val_loader = DataLoader(  
    val_dataset,  
    batch_size=batch_size_eval,  
    shuffle=False,  
    num_workers=0  
)

test_loader = DataLoader(  
    test_dataset,  
    batch_size=batch_size_eval,  
    shuffle=False,  
    num_workers=0  
)



class CLIPDatePalmClassifier(nn.Module):  

    def __init__(self, pretrained_model_name):  
        super().__init__()  

        self.clip = CLIPModel.from_pretrained(  
            pretrained_model_name  
        )

    def forward(self, pixel_values, input_ids, attention_mask):  

        vision_outputs = self.clip.vision_model(  
            pixel_values=pixel_values  
        )

        image_features = self.clip.visual_projection(  
            vision_outputs.pooler_output  
        )

        text_outputs = self.clip.text_model(  
            input_ids=input_ids,  
            attention_mask=attention_mask  
        )

        text_features = self.clip.text_projection(  
            text_outputs.pooler_output  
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


model = CLIPDatePalmClassifier(model_name).to(device)  

criterion = nn.CrossEntropyLoss()  

optimizer = optim.AdamW(  
    model.parameters(),  
    lr=learning_rate,  
    weight_decay=0.01  
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(  
    optimizer,  
    mode="min",  
    factor=0.1,  
    patience=3  
)



def evaluate(model, loader):  

    model.eval()  

    total_loss = 0.0  
    correct = 0  
    total = 0  

    with torch.no_grad():  
        for inputs, labels in loader:  

            inputs = inputs.to(device)  
            labels = labels.to(device)  

            outputs = model(  
                pixel_values=inputs,  
                input_ids=text_input_ids,  
                attention_mask=text_attention_mask  
            )

            loss = criterion(outputs, labels)  

            count = labels.size(0)  
            total_loss += loss.item() * count  

            predictions = outputs.argmax(dim=1)  
            correct += (predictions == labels).sum().item()  
            total += count  

    average_loss = total_loss / total  
    accuracy = 100.0 * correct / total  

    return average_loss, accuracy  



if __name__ == "__main__":
    

    best_val_loss = float("inf")  
    epochs_no_improve = 0  

    history = {  
        "train_loss": [],  
        "val_loss": [],  
        "val_accuracy": []  
    }

    for epoch in range(num_epochs):  

        model.train()  

        running_loss = 0.0  
        train_count = 0  

        for inputs, labels in train_loader:  

            inputs = inputs.to(device)  
            labels = labels.to(device)  

            optimizer.zero_grad()  

            outputs = model(  
                pixel_values=inputs,  
                input_ids=text_input_ids,  
                attention_mask=text_attention_mask  
            )

            loss = criterion(outputs, labels)  

            loss.backward()  
            optimizer.step()  

            count = labels.size(0)  
            running_loss += loss.item() * count  
            train_count += count  

        train_loss = running_loss / train_count  

        val_loss, val_accuracy = evaluate(model, val_loader)  

        scheduler.step(val_loss)  

        current_lr = optimizer.param_groups[0]["lr"]  

        history["train_loss"].append(train_loss)  
        history["val_loss"].append(val_loss)  
        history["val_accuracy"].append(val_accuracy)  

        print(  
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.2f}% | "
            f"LR: {current_lr:.6g}"
        )

        if val_loss < best_val_loss:  

            best_val_loss = val_loss  
            epochs_no_improve = 0  

            torch.save({  
                "model_state_dict": model.state_dict(),  
                "class_names": class_names,  
                "class_descriptions": class_descriptions,  
                "num_classes": num_classes,  
                "model_name": model_name  
            }, best_model_path)  

            print("Best multimodal CLIP model saved.")  

        else:  
            epochs_no_improve += 1  

            if epochs_no_improve >= early_stopping_patience:  
                print("Early stopping triggered.")  
                break  

    print("\nTraining completed.")  

    

    plt.figure(figsize=(8, 5))  
    plt.plot(history["train_loss"], label="Training Loss")  
    plt.plot(history["val_loss"], label="Validation Loss")  
    plt.xlabel("Epoch")  
    plt.ylabel("Loss")  
    plt.title("CLIP Vision + Text - Training and Validation Loss")  
    plt.legend()  
    plt.grid(True)  
    plt.tight_layout()  
    plt.show()  

    plt.figure(figsize=(8, 5))  
    plt.plot(history["val_accuracy"], label="Validation Accuracy")  
    plt.xlabel("Epoch")  
    plt.ylabel("Accuracy (%)")  
    plt.title("CLIP Vision + Text - Validation Accuracy")  
    plt.legend()  
    plt.grid(True)  
    plt.tight_layout()  
    plt.show()  



