document.addEventListener("DOMContentLoaded", () => {
    const form = document.querySelector("form[action='/predict']");
    if (!form) return;

    form.addEventListener("submit", () => {
        const submitButton = form.querySelector("button[type='submit']");
        if (submitButton) {
            submitButton.disabled = true;
            submitButton.setAttribute("aria-busy", "true");
            submitButton.textContent = "Analyzing...";
        }
    });
});
