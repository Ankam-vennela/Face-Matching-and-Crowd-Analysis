
const API_BASE_URL = "https://YOUR-BACKEND-NAME.onrender.com";

const uploadForm = document.getElementById("uploadForm");

uploadForm.addEventListener("submit", async function(event) {
    event.preventDefault();

    const status = document.getElementById("status");
    const button = document.getElementById("analyzeButton");

    const formData = new FormData(uploadForm);

    status.textContent = "Processing with InsightFace...";
    button.disabled = true;

    try {
        const response = await fetch(`${API_BASE_URL}/analyze`, {
            method: "POST",
            body: formData
        });

        const result = await response.json();

        console.log("Backend response:", result);

        if (!response.ok || result.error) {
            throw new Error(result.error || "Analysis failed");
        }

        sessionStorage.setItem(
            "analysisResult",
            JSON.stringify(result)
        );

        window.location.href = "/result.html";

    } catch(error) {
        console.error(error);
        status.textContent = "Error: " + error.message;
        button.disabled = false;
    }
});
