const uploadForm = document.getElementById("uploadForm");
console.log("SCRIPT JS LOADED SUCCESSFULLY");
uploadForm.addEventListener("submit", async function(event) {
console.log("SUCCESSFULLY");
    event.preventDefault();

    const status = document.getElementById("status");
    const button = document.getElementById("analyzeButton");

    const formData = new FormData(uploadForm);

    status.textContent = "Processing images with InsightFace...";
    button.disabled = true;

    try {

        const response = await fetch("/analyze", {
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

        window.location.href = "/results";

    } catch(error) {

        console.error(error);

        status.textContent = "Error: " + error.message;

        button.disabled = false;

    }

});