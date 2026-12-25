
document.addEventListener("DOMContentLoaded", () => {

    const sidebar = document.getElementById("sidebar");
    const overlay = document.getElementById("sidebar-overlay");
    const menuButton = document.getElementById("menu-button");

    function closeSidebar() {

        sidebar?.classList.remove("open");
        overlay?.classList.remove("visible");

        menuButton?.setAttribute(
            "aria-expanded",
            "false"
        );

    }

    menuButton?.addEventListener("click", () => {

        const isOpen = sidebar.classList.toggle("open");

        overlay.classList.toggle(
            "visible",
            isOpen
        );

        menuButton.setAttribute(
            "aria-expanded",
            String(isOpen)
        );

    });

    overlay?.addEventListener(
        "click",
        closeSidebar
    );

    document.addEventListener("keydown", event => {

        if (event.key === "Escape") {
            closeSidebar();
        }

    });

    document.querySelectorAll(".nav-link").forEach(link => {

        link.addEventListener(
            "click",
            closeSidebar
        );

    });

    async function checkEngineStatus() {

        const status = document.getElementById(
            "engine-status"
        );

        const description = document.getElementById(
            "engine-description"
        );

        const dot = document.getElementById(
            "engine-dot"
        );

        try {

            const response = await fetch(
                "/api/health",
                { cache: "no-store" }
            );

            if (!response.ok) {
                throw new Error("Server unavailable");
            }

            const data = await response.json();

            if (!data.success) {
                throw new Error("Engine unavailable");
            }

            status.textContent = "AI Engine Online";

            description.textContent =
                `${data.available_models}/${data.total_models} models available · CPU`;

            dot.classList.remove("offline");

        } catch (error) {

            status.textContent = "AI Engine Offline";

            description.textContent =
                "Unable to connect to the Flask server.";

            dot.classList.add("offline");

        }

    }

    async function checkModelAvailability() {

        const badges = document.querySelectorAll(
            "[data-model]"
        );

        if (!badges.length) {
            return;
        }

        try {

            const response = await fetch(
                "/api/models",
                { cache: "no-store" }
            );

            if (!response.ok) {
                throw new Error("Models unavailable");
            }

            const data = await response.json();

            badges.forEach(badge => {

                const language = badge.dataset.model;

                const available =
                    data.models?.[language]?.available === true;

                badge.textContent = available
                    ? "Available"
                    : "Unavailable";

                badge.classList.toggle(
                    "available",
                    available
                );

                badge.classList.toggle(
                    "unavailable",
                    !available
                );

            });

        } catch (error) {

            badges.forEach(badge => {

                badge.textContent = "Unavailable";

                badge.classList.remove("available");
                badge.classList.add("unavailable");

            });

        }

    }

    checkEngineStatus();
    checkModelAvailability();

    setInterval(
        checkEngineStatus,
        30000
    );

});
