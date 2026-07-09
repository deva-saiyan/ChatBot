window.addEventListener("load", function () {
    const loader = document.getElementById("pageLoader");

    setTimeout(() => {
        loader.classList.add("hide");
    }, 800);
});

function copyText() {
    const text = document.querySelector("pre");

    if (!text) {
        alert("No text found to copy.");
        return;
    }

    navigator.clipboard.writeText(text.innerText)
        .then(() => {
            alert("Text copied successfully!");
        })
        .catch(() => {
            alert("Failed to copy text.");
        });
}