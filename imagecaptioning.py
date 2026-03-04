import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import gradio as gr
import requests
from io import BytesIO
import tempfile
import os
from datasets import load_dataset

# Step 1: Load the Pretrained Model
print("Loading model and processor...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")
print("Model and processor loaded successfully.")

# Step 2: Load the Conceptual Captions Dataset
# We use streaming=True to avoid downloading the entire massive dataset at once.
print("Connecting to Conceptual Captions dataset...")
cc_dataset = load_dataset("conceptual_captions", split="train", streaming=True)
cc_iterator = iter(cc_dataset)

def fetch_cc_image():
    """Fetches a valid image from the conceptual_captions dataset."""
    while True:
        try:
            sample = next(cc_iterator)
            image_url = sample['image_url']
            ground_truth = sample['caption']
            
            # Fetch image
            response = requests.get(image_url, stream=True, timeout=5)
            response.raise_for_status()
            image = Image.open(BytesIO(response.content)).convert("RGB")
            
            # Save image to a temporary file
            temp_dir = tempfile.gettempdir()
            filename = f"cc_image_{abs(hash(image_url))}.jpg"
            temp_path = os.path.join(temp_dir, filename)
            image.save(temp_path)
            
            return temp_path, ground_truth
        except Exception:
            # If a URL is broken, skip to the next image
            continue

# Step 3: Define the Image Captioning Function
def caption_image(image_path):
    """Generates a caption for a given image path."""
    if not image_path:
        return "Please upload an image."

    try:
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        outputs = model.generate(**inputs, max_new_tokens=80, num_beams=5, early_stopping=True)
        caption = processor.decode(outputs[0], skip_special_tokens=True)
        return caption
    except Exception as e:
        return f"Error processing image: {e}"

# Step 4: Build the Interactive Gradio Web App
with gr.Blocks(title="AI Image Captioning Chatbot") as demo:
    gr.Markdown("# Image Captioning with Conceptual Captions Dataset & Chatbot Interface")
    gr.Markdown("This app replaces the manual URL scraper with the **Conceptual Captions** dataset. You can either fetch a random image from the dataset or upload your own, generate a caption, **edit it**, and save it to the chatbot history.")

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="filepath", label="Image Source")
            
            with gr.Row():
                fetch_btn = gr.Button("Fetch from Conceptual Captions Dataset")
                generate_btn = gr.Button("Generate Caption", variant="primary")
                
            gt_caption_text = gr.Markdown(visible=False)
            
            gr.Markdown("### Edit your caption before sending:")
            caption_eval = gr.Textbox(label="Generated Caption", interactive=True, lines=2)
            
            submit_btn = gr.Button("Submit to Chatbot")

        with gr.Column(scale=1):
            chatbot = gr.Chatbot(label="Captioning History", editable="all")
            clear_btn = gr.Button("Clear Chat")

    # Fetching from dataset
    def fetch_and_display():
        path, gt = fetch_cc_image()
        gt_md = f"**Dataset Ground Truth Caption:** {gt}"
        return path, gt_md, gr.update(visible=True), ""

    fetch_btn.click(
        fn=fetch_and_display, 
        inputs=[], 
        outputs=[image_input, gt_caption_text, gt_caption_text, caption_eval]
    )

    # Generating caption
    generate_btn.click(
        fn=caption_image,
        inputs=[image_input],
        outputs=[caption_eval]
    )

    # Submitting to chatbot history
    def send_to_chat(history, image_path, formatted_caption):
        if history is None:
            history = []
        
        if image_path:
            # Gradio 6.x uses message dicts with role/content
            history.append({"role": "user", "content": {"path": image_path, "alt_text": "Uploaded image"}})
        else:
            history.append({"role": "user", "content": "No image provided."})
        
        history.append({"role": "assistant", "content": formatted_caption if formatted_caption else "No caption generated."})
        return history, None, "" # Clear the forms after sending

    submit_btn.click(
        fn=send_to_chat,
        inputs=[chatbot, image_input, caption_eval],
        outputs=[chatbot, image_input, caption_eval]
    )
    
    # Clear chat
    clear_btn.click(lambda: [], None, chatbot)

# Step 5: Run the Application and Publish Directly in Gradio (share=True)
if __name__ == "__main__":
    demo.launch(share=True)
