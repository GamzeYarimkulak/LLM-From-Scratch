import torch
import torch.nn as nn

class MasterCausalAttention(nn.Module):

    def __init__(self,embedding_dim,output_dim,context_length,device,dropout_rate=0):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.output_dim = output_dim
        self.device = device

        self.q_weights = nn.Linear(embedding_dim,embedding_dim,bias=False,device=device)
        self.k_weights = nn.Linear(embedding_dim,embedding_dim,bias=False,device=device)
        self.v_weights = nn.Linear(embedding_dim,embedding_dim,bias=False,device=device)
        self.dropout = nn.Dropout(dropout_rate)
        self.register_buffer("mask",torch.tril(torch.ones(context_length,context_length,device=device)))
        self.context_length = context_length

    def forward(self,x):
        number_of_tokens = x.shape[0]
        #truncate the context length to context length of the model
        x = x[:self.context_length]
        q = self.q_weights(x)
        k = self.k_weights(x)
        v = self.v_weights(x)

        attention_scores = q @ k.T
        attention_scores = attention_scores.masked_fill(
            self.mask.bool()[:number_of_tokens,:number_of_tokens] == 0, float("-inf")
        )
        attention_scores = torch.softmax(attention_scores / k.shape[-1]**0.5,dim=1)
        attention_scores = self.dropout(attention_scores)
      
        return  attention_scores @ v
    
    def __repr__(self):
        return f"""MasterCausalAttention(
  (q_weights): Linear(in_features={self.embedding_dim}, out_features={self.output_dim}, bias=False)
  (k_weights): Linear(in_features={self.embedding_dim}, out_features={self.output_dim}, bias=False)
  (v_weights): Linear(in_features={self.embedding_dim}, out_features={self.output_dim}, bias=False)
  (dropout): Dropout(p={self.dropout.p})
  (mask): Buffer(shape={self.mask.shape})
)"""