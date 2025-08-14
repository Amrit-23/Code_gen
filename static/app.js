async function generateCode() {
  const prompt = document.getElementById("prompt").value;
  const output = document.getElementById("output");
  output.textContent = "⏳ Generating code...";

  const response = await fetch("/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt: prompt })
  });

  const result = await response.json();
  output.textContent = result.code || "❌ Error: " + result.error;
}