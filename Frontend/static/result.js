
const API_BASE_URL = "https://YOUR-BACKEND-NAME.onrender.com";

const loading = document.getElementById("loading");
const resultDetails = document.getElementById("resultDetails");
const mediaResult = document.getElementById("mediaResult");
const errorMessage = document.getElementById("errorMessage");

console.log("RESULT JS LOADED");

const storedResult = sessionStorage.getItem("analysisResult");

if (!storedResult) {

    loading.textContent = "No analysis data received.";

} else {

    const result = JSON.parse(storedResult);

    loading.textContent = "";

    if (result.error) {

        errorMessage.textContent = result.error;

    } else {

        resultDetails.innerHTML = `
            <h2>Analysis Completed</h2>
            <p>Faces detected: <strong>${result.faces_detected}</strong></p>
            <p>Best similarity: <strong>${result.similarity_percentage}%</strong></p>
        `;

        if (result.media_type === "image") {

            const image = document.createElement("img");

            image.src = API_BASE_URL + result.result_image;
            image.className = "result-media";
            image.alt = "Processed crowd image";

            mediaResult.appendChild(image);

        } else if (result.media_type === "video") {

            const video = document.createElement("video");

            video.src = API_BASE_URL + result.result_video;
            video.controls = true;
            video.className = "result-media";

            mediaResult.appendChild(video);
        }
    }
}
