// The Null Ledger: shared theme toggle. The choice is remembered per visitor
// and announced with an "nl-theme" event so pages with charts can redraw.
(function () {
  var r = document.documentElement, b = document.getElementById("nl-theme");
  function cur() {
    return r.getAttribute("data-theme") ||
      (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  }
  function label() { if (b) { var d = cur() === "dark"; b.textContent = d ? "\u2600" : "\u263E";
    b.setAttribute("aria-label", d ? "Switch to light mode" : "Switch to dark mode"); } }
  label();
  if (b) b.addEventListener("click", function () {
    var next = cur() === "dark" ? "light" : "dark";
    r.setAttribute("data-theme", next);
    try { localStorage.setItem("nl-theme", next); } catch (e) {}
    label();
    window.dispatchEvent(new Event("nl-theme"));
  });
})();
