document.addEventListener("DOMContentLoaded", () => {
    const form = document.querySelector("form[action='/predict']");
    if (!form) return;

    const submitButton = form.querySelector("button[type='submit']");
    const textarea = form.querySelector("textarea[name='text']");

    const resetButton = () => {
        if (submitButton) {
            submitButton.disabled = false;
            submitButton.removeAttribute("aria-busy");
            submitButton.textContent = "Analyze Sentiment";
        }
    };

    window.addEventListener("pageshow", (event) => {
        if (event.persisted) resetButton();
    });

    form.addEventListener("submit", (event) => {
        if (textarea && !textarea.value.trim()) {
            event.preventDefault();
            textarea.focus();
            return;
        }
        if (submitButton) {
            submitButton.disabled = true;
            submitButton.setAttribute("aria-busy", "true");
            submitButton.textContent = "Analyzing...";
        }
    });
});
