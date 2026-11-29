document.addEventListener("DOMContentLoaded", () => {
  if (window.lucide) {
    window.lucide.createIcons();
  }

  const rail = document.getElementById("team-rail");
  const menu = document.getElementById("tf-mobile-menu");
  const scrim = document.getElementById("tf-mobile-scrim");
  const setNav = (open) => {
    if (!rail || !menu || !scrim) return;
    rail.classList.toggle("nav-open", open);
    scrim.classList.toggle("open", open);
    menu.setAttribute("aria-expanded", String(open));
  };
  menu?.addEventListener("click", () => {
    setNav(!rail?.classList.contains("nav-open"));
  });
  scrim?.addEventListener("click", () => setNav(false));
  rail?.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => setNav(false));
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") setNav(false);
  });

  const evidenceTabs = document.querySelectorAll("[data-evidence-filter]");
  evidenceTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const filter = tab.getAttribute("data-evidence-filter") || "all";
      evidenceTabs.forEach((item) => item.classList.toggle("active", item === tab));
      document.querySelectorAll("[data-evidence-status]").forEach((item) => {
        const status = item.getAttribute("data-evidence-status");
        item.setAttribute(
          "data-hidden",
          String(filter !== "all" && status !== filter),
        );
      });
    });
  });

  const links = Array.from(document.querySelectorAll('a[href^="#ev-"]'));
  links.forEach((link) => {
    link.addEventListener("click", () => {
      const target = document.querySelector(link.getAttribute("href") || "");
      if (!target) return;
      target.style.outline = "2px solid rgba(15,118,110,.35)";
      target.style.outlineOffset = "3px";
      window.setTimeout(() => {
        target.style.outline = "";
        target.style.outlineOffset = "";
      }, 1600);
    });
  });
});

