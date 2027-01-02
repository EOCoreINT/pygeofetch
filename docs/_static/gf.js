/* Click a figure to enlarge it; click again or press Escape to close. */
document.addEventListener("DOMContentLoaded", function () {
  var box;
  function close() { if (box) { box.remove(); box = null; } }
  document.querySelectorAll("article figure img").forEach(function (img) {
    img.addEventListener("click", function (e) {
      e.preventDefault();
      close();
      box = document.createElement("div"); box.className = "gf-lightbox";
      var big = document.createElement("img"); big.src = img.currentSrc || img.src; big.alt = img.alt;
      box.appendChild(big); box.addEventListener("click", close); document.body.appendChild(box);
    });
  });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") close(); });
});
