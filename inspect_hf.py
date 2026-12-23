from transformers import GPT2LMHeadModel

model = GPT2LMHeadModel.from_pretrained("gpt2")
state_dict = model.state_dict()

for k, v in state_dict.items():
    print(k, tuple(v.shape))
