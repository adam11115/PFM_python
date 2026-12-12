(() => {
  const app = document.querySelector('[data-testid="stApp"]');
  if (!app || app.dataset.wbTheme) return;

  const updateTheme = () => {
    app.dataset.wbTheme = getComputedStyle(app).colorScheme === "dark" ? "dark" : "light";
  };

  new MutationObserver(updateTheme).observe(app, {
    attributes: true,
    attributeFilter: ["class", "style"]
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", updateTheme);
  updateTheme();

  app.addEventListener("click", (event) => {
    const button = event.target.closest("[data-wb-output-toggle]");
    if (button) {
      const workspace = button.closest(".st-key-workspace_shell");
      if (!workspace) return;
      const expanded = workspace.dataset.outputExpanded !== "true";
      workspace.dataset.outputExpanded = String(expanded);
      button.setAttribute("aria-expanded", String(expanded));
      return;
    }

    if (!event.target.closest("[data-wb-theme-trigger]")) return;
    const menu = app.querySelector('[data-testid="stMainMenuButton"]');
    if (menu) {
      menu.focus();
      menu.click();
    }
  });
})();
