// Applies a pinned colour scheme before first paint (no flash of the wrong
// theme). Loaded synchronously from <head> right after the colour-scheme meta;
// kept tiny on purpose. Without JS the page simply follows the OS setting.
try {
  var pinned = localStorage.getItem("color-scheme");
  if (pinned === "light" || pinned === "dark") {
    document.querySelector('meta[name="color-scheme"]').content = pinned;
  }
} catch (e) { /* storage blocked: follow the system scheme */ }
