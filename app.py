from flask import Flask, render_template, request
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

app = Flask(__name__)

# Load model
MODEL_DIR = "./codegen_model"
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def generate_code(prompt, max_tokens=256, temperature=0.2, top_p=0.95):
    if not prompt.endswith(":"):
        prompt += ":\n"

    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=512)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    output_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_length=input_ids.shape[1] + max_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    output = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    generated_code = output[len(prompt):].strip()

    lines = generated_code.splitlines()

    # Stop at the first blank line or line with only spaces
    final_lines = []
    seen = set()
    for line in lines:
        if line.strip() == "":
            break
        if line not in seen:
            final_lines.append(line)
            seen.add(line)

    return "\n".join(final_lines).strip()

@app.route("/", methods=["GET", "POST"])
def index():
    code = ""
    if request.method == "POST":
        prompt = request.form.get("prompt", "")
        try:
            code = generate_code(prompt)
        except Exception as e:
            code = f"Error: {str(e)}"
    return render_template("index.html", code=code)

if __name__ == "__main__":
    app.run(debug=True)
