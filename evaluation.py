from train import *

try:                                                                         
    checkpoint = torch.load(                                 
        best_model_path,                                    
        map_location=device,                                         
        weights_only=True                                                               
    )

except (TypeError, RuntimeError):                                                                    
    checkpoint = torch.load(                                                         
        best_model_path,                            
        map_location=device,                                            
        weights_only=False                                                                          
    )

model.load_state_dict(checkpoint["model_state_dict"])                                           
model.eval()                              

with open(class_names_path, "w", encoding="utf-8") as file:                                 
    json.dump(class_names, file, ensure_ascii=False, indent=4)                                           

print("\nBest model loaded:", best_model_path)                                       
print("Class names saved:", class_names_path)                                             
print("Text descriptions saved:", descriptions_path)                                       

                                              

test_loss, test_accuracy = evaluate(model, test_loader)                                           

print("\n========== FINAL TEST RESULTS ==========")                                   
print(f"Test Loss: {test_loss:.4f}")                             
print(f"Test Accuracy: {test_accuracy:.2f}%")                               
print("Test images:", len(test_dataset))                                       

                                                       

all_preds = []                                
all_labels = []                                  

model.eval()                                                  

with torch.no_grad():                                      
    for inputs, labels in test_loader:                                       

        inputs = inputs.to(device)                                            

        outputs = model(                                                         
            pixel_values=inputs,                                
            input_ids=text_input_ids,                                   
            attention_mask=text_attention_mask                               
        )

        predictions = outputs.argmax(dim=1).cpu().tolist()                                                   

        all_preds.extend(predictions)                                               
        all_labels.extend(labels.tolist())                                                         

print("\n========== CLASSIFICATION REPORT ==========")                                

print(classification_report(                                             
    all_labels,                                      
    all_preds,                                    
    labels=list(range(num_classes)),                                              
    target_names=class_names,                                          
    zero_division=0                                                   
))

cm = confusion_matrix(                                    
    all_labels,                                      
    all_preds,                            
    labels=list(range(num_classes))                             
)

fig, ax = plt.subplots(figsize=(11, 9))                                                       

ConfusionMatrixDisplay(                                           
    confusion_matrix=cm,                                
    display_labels=class_names                                 
).plot(
    ax=ax,                            
    xticks_rotation=90,                                                       
    values_format="d"                                             
)

plt.title("CLIP Vision + Text - Test Confusion Matrix")                                 
plt.tight_layout()                                                          
plt.show()                       

                                       

def predict_image(image_path, top_k=3):                                                                          

    if not os.path.isfile(image_path):                                        
        raise FileNotFoundError(f"Image not found: {image_path}")                                                

    with Image.open(image_path) as img:                             
        original_image = img.convert("RGB")                             

    input_image = eval_transform(original_image).unsqueeze(0).to(device)                                                      

    model.eval()                              

    with torch.no_grad():                                      

        logits = model(                                                                 
            pixel_values=input_image,                              
            input_ids=text_input_ids,                                         
            attention_mask=text_attention_mask                                 
        )

        probabilities = torch.softmax(logits, dim=1)[0]                                                                    

        k = min(top_k, num_classes)                                                          

        top_probabilities, top_indices = torch.topk(probabilities, k=k)                                          

    predicted_idx = top_indices[0].item()                                                    
    predicted_class = class_names[predicted_idx]                                          

    print("\n========== IMAGE PREDICTION ==========")                                   
    print("Image:", image_path)                                          
    print("Predicted class:", predicted_class)                              
    print("Description:", class_descriptions[predicted_class])                                    

    print("\nTop predictions:")                                              

    for probability, idx in zip(top_probabilities.tolist(), top_indices.tolist()):                                    
        class_name = class_names[idx]                                          

        print(f"\n{class_name}: {probability * 100:.2f}%")                                    
        print("Description:", class_descriptions[class_name])                                          

    plt.figure(figsize=(7, 6))                                            
    plt.imshow(original_image)                              
    plt.axis("off")                    
    plt.title(                                                               
        f"Prediction: {predicted_class}\n"
        f"Relative score: {probabilities[predicted_idx].item() * 100:.2f}%"
    )
    plt.tight_layout()                      
    plt.show()                                   

    return predicted_class, class_descriptions[predicted_class]                                         

                  

print("\nTraining and evaluation completed successfully.")