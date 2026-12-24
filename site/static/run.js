const gate = document.getElementById("gate");
const paused = document.getElementById("paused");
const again = document.getElementById("again");

function show(choice) {
  document.querySelectorAll("[data-when]").forEach((el) => { el.hidden = el.dataset.when !== choice; });
  gate.hidden = paused.hidden = Boolean(choice);
  again.hidden = !choice;
}

gate.addEventListener("click", (event) => {
  const choice = event.target.dataset.choice;
  if (!choice) return;
  show(choice);
  again.focus({ preventScroll: true });
});
again.addEventListener("click", () => {
  show(null);
  gate.querySelector("button").focus({ preventScroll: true });
});
