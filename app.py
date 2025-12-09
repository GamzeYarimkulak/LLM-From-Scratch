import os
import sys

import torch
import gradio as gr

# Add current directory to Python path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Import modules directly from root (files are in root, not in v1/ folder)
import master_model
import master_tokenizer

model,tokenizer,model_status =None,None,"Not loaded"

def load_model(custom_model_path=None):
  try:
    # Files are in root directory, not in v1/ folder
    m_tokenizer = master_tokenizer.MasterTokenizer("tokenizer.json")
    print(f"Tokenizer loaded successfully, vocab_size: {len(m_tokenizer.vocab)}")

    context_length = 19
    vocab_size = 88
    embedding_dim = 4
    num_heads = 2
    num_layers = 3

    model = master_model.MasterModel(vocab_size, embedding_dim, context_length, num_layers)
    if custom_model_path and os.path.exists(custom_model_path):
        model.load_state_dict(torch.load(custom_model_path))
    else:
        model.load_state_dict(torch.load("m_model.pth"))
    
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

def chat_with_model(message, chat_history, max_new_tokens, temperature, top_k, top_p):
    try:
        # Tokenizer.encode() returns a tensor, convert to list first
        tokens_tensor = tokenizer.encode(message)
        tokens = tokens_tensor.tolist() if isinstance(tokens_tensor, torch.Tensor) else tokens_tensor
        
        if len(tokens) > 25:
            tokens = tokens[-25:]

        with torch.no_grad():
            actual_max_tokens = min(max_new_tokens, 32 - len(tokens))
            # Create tensor with batch dimension: (1, seq_len)
            input_tensor = torch.tensor([tokens], dtype=torch.long)
            generated_tokens = model.generate(
                input_tensor,
                actual_max_tokens,
                temperature=temperature,
                top_k=top_k if top_k > 0 else None,
                top_p=top_p
            )

        response = tokenizer.decode(generated_tokens)
        
        # Remove original message from response if present
        if message in response:
            response = response.replace(message, "").strip()

        if len(response) <= 0:
            response = "I'm sorry, I don't know the answer to that question."

        chat_history.append((message, response))
        return chat_history, ""
    except Exception as e:
        error_msg = f"Error: {str(e)}"
        return chat_history, error_msg
       



with gr.Blocks(title="Master Model Chat", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚀 Master Model Chat")
    gr.Markdown("Chat with a custom transformer language model built from scratch! This model specializes in geographical knowledge.")

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=500, label="Chatbot", show_label=True)
            msg = gr.Textbox(
                placeholder="Type your message here... (e.g., 'the capital of the united states')",
                label="Your message",
                lines=2
            )
            with gr.Row():
                send = gr.Button("Send", variant="primary", scale=1)
                clear = gr.Button("Clear", scale=1)
        
        with gr.Column(scale=1):
            gr.Markdown("### ⚙️ Generation Settings")
            max_new_tokens = gr.Slider(
                minimum=1,
                maximum=30,
                value=20,
                step=1,
                label="Max Tokens",
                info="Maximum tokens to generate"
            )
            
            temperature = gr.Slider(
                minimum=0.1,
                maximum=2.0,
                value=0.7,
                step=0.1,
                label="Temperature",
                info="Randomness: lower = deterministic, higher = creative"
            )
            
            top_k = gr.Slider(
                minimum=0,
                maximum=100,
                value=10,
                step=1,
                label="Top-k",
                info="Consider top k tokens (0 = disabled)"
            )
            
            top_p = gr.Slider(
                minimum=0.1,
                maximum=1.0,
                value=0.9,
                step=0.05,
                label="Top-p (Nucleus)",
                info="Cumulative probability threshold"
            )

    with gr.Accordion("📊 Model Status", open=False):
        status = gr.Textbox(
            label="Status",
            value=model_status,
            interactive=False,
        )

    def send_message(message, chat_history, max_new_tokens, temperature, top_k, top_p):
        if not message.strip():
            return chat_history, ""
        return chat_with_model(message, chat_history, max_new_tokens, temperature, top_k, top_p)
    
    send.click(
        send_message,
        inputs=[msg, chatbot, max_new_tokens, temperature, top_k, top_p],
        outputs=[chatbot, msg]
    )
    
    clear.click(lambda: ([], ""), outputs=[chatbot, msg])


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port, share=False)
        