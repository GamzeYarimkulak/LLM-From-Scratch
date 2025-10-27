import os

import torch
import gradio as gr

import v1.master_model as master_model
import v1.master_tokenizer as master_tokenizer

model,tokenizer,model_status =None,None,"Not loaded"

def load_model(custom_model_path=None):
  try:
    m_tokenizer = master_tokenizer.MasterTokenizer("v1/tokenizer.json")
    print("Tokenizer loaded successfully, vocab_size:{len(m_tokenizer.vocab)}")

    context_length = 19
    vocab_size = 88  # Checkpoint'teki vocab size ile uyumlu
    embedding_dim = 4
    num_heads = 2
    num_layers = 3

    model = master_model.MasterModel(vocab_size,embedding_dim,context_length,num_layers)
    if custom_model_path and os.path.exists(custom_model_path):
        model.load_state_dict(torch.load(custom_model_path))
    else:
        model.load_state_dict(torch.load("v1/m_model.pth"))
    
    model.eval()
    print(f"Model loaded successfully, vocab_size {len(m_tokenizer.vocab)}")
    return model,m_tokenizer,"model loaded successfully"
  except Exception as e:
    print(f"Error loading model: {e}")
    return None,None,"Error loading model"

try:
    model,tokenizer,model_status = load_model()
except Exception as e:
    print(f"Error loading model: {e}")
    model,tokenizer,model_status = None,None,"Error loading model"

print(model_status)

if model is not None:
    print("Model loaded successfully")

def chat_with_model(message,chat_history,max_new_tokens):
    try:
        tokens = tokenizer.encode(message)
        if len(tokens) > 25:
            tokens = tokens[-25:]

        with torch.no_grad():
            actual_max_tokens = min(max_new_tokens,32 -len(tokens))
            generated_tokens = model.generate(torch.tensor([tokens]),actual_max_tokens)

        response = tokenizer.decode(generated_tokens)

        original_response = tokenizer.decode(generated_tokens)
        if response.startswith(original_message):
            response = response[len(original_message):]

        if len(response) <=0:
            response = "I'm sorry, I don't know the answer to that question."

        chat_history.append((message,response))
        return chat_history,response
    except Exception as e:
        print(f"Error in chat_with_model: {e}")
        return chat_history,"Error in chat_with_model"
       



with gr.Blocks(title = "Master Model Chat") as demo:
    gr.Markdown("# Master Model Chat")
    gr.Markdown("Chat with a custom transformer langauge model built from scracth!This model specializers in geographical knowledeg")

    chatbot = gr.Chatbot(height=400)
    msg = gr.Textbox(placeholder="Enter your prompt here...",label="Message")
    
    with gr.Row():
        send = gr.Button("Send",variant="primary")
        clear = gr.Button("Clear")

    max_new_tokens = gr.Slider(
        minimum=1,
        maximum=30,
        value=20,
        step=1,
        label="Max New Tokens",
        info="The maximum number of new tokens to generate"
    )

    gr.Markdown("## Load Custom Model")
    with gr.Row():
        custom_model_path = gr.Textbox(
            placeholder="https://github.com/malibayram/llm-from-scratch/blob/main/u_model_4000.pth",
            label="Custom Model URL",
            scale=4
            )
        load_url_button = gr.Button("Load Custom Model",variant="primary",scale=1)

    with gr.Row():
        model_file = gr.File(
            label="Custom Model File",
            file_types=[".pth",".pt",".pkl",".ckpt",".bin"],
            )
        load__file_button = gr.Button("Load Custom Model",variant="primary")

    status = gr.Textbox(
        label="Status",
        value=model_status,
        interactive=False,
        )

    def send_message(message,chat_history,max_new_tokens):
        if not message.strip():
            return chat_history,""

        return chat_with_model(message,chat_history,max_new_tokens)


if __name__ == "__main__":
    demo.launch(share=True)
        