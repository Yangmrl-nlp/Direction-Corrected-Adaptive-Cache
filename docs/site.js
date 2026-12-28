"use strict";

const samples = {
  chair: ["FLUX.1-dev", "A black and white cat sitting on top of a chair.", "square"],
  tennis: ["FLUX.1-dev", "A man holding a tennis racket in the air.", "square"],
  whale: ["MiniMax-H3 · Video frame", "A whale and a seagull flying side by side.", "wide"],
  kitchen: ["Wan2.1-T2V-1.3B · Video frame", "Table, pan left.", "wide"],
  collage: ["Qwen-Image-Edit", "Generate a collage-style artwork.", "portrait"]
};
const pair = document.querySelector("#pair");
const split = document.querySelector("#split");
const caption = document.querySelector("#caption");
const tag = document.querySelector("#tag");
let example = "chair";
let mode = "fast";
let request = 0;

function updateSplit() {
  pair.style.setProperty("--split", split.value + "%");
  split.setAttribute("aria-valuetext", split.value + "% dense");
}
split.addEventListener("input", updateSplit);
updateSplit();

async function showExample() {
  const id = ++request;
  const [model, description, view] = samples[example];
  const images = ["dense", mode].map((suffix) => {
    const image = new Image();
    image.src = "assets/" + example + "-" + suffix + ".webp";
    return image;
  });
  try {
    await Promise.all(images.map((image) => image.decode()));
    if (id !== request) return;
    pair.dataset.view = view;
    const [dense, result] = images;
    pair.querySelector(".dense").src = dense.src;
    pair.querySelector(".result").src = result.src;
    pair.querySelector(".result").alt = "DCA² output. " + description;
    tag.textContent = mode === "fast" ? "DCA² · θ 0.2" : "DCA² · θ 0.1";
    caption.textContent = model + " · " + description;
  } catch {
    if (id === request) caption.textContent = "Could not load this pair. Select another example or retry.";
  }
}

function select(group, action) {
  const buttons = group.querySelectorAll("button");
  buttons.forEach((button) => {
    button.addEventListener("click", () => {
      buttons.forEach((other) => other.setAttribute("aria-pressed", String(other === button)));
      action(button.dataset);
    });
  });
}
select(document.querySelector("#samples"), (data) => {
  example = data.case;
  showExample();
});
select(document.querySelector("#compare .switch"), (data) => {
  mode = data.mode;
  showExample();
});
select(document.querySelector("#results .switch"), (data) => {
  const theta = data.mode === "fast" ? "0.2" : "0.1";
  document.querySelectorAll("tbody tr").forEach((row) => {
    const [seconds, speedup, score] = row.dataset[data.mode].split("|");
    row.cells[2].textContent = seconds + " s";
    row.querySelector("strong").textContent = speedup + "×";
    row.querySelector("b").textContent = score;
  });
  document.querySelector("#table-title").textContent = "DCA² at θ = " + theta + " compared with dense inference";
});

const copy = document.querySelector("#copy-command");
copy.addEventListener("click", async () => {
  const snippet = document.querySelector("pre code");
  const status = copy.querySelector("span");
  try {
    await navigator.clipboard.writeText(snippet.textContent);
    status.textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(snippet);
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    status.textContent = "Selected";
  }
  window.setTimeout(() => { status.textContent = "Copy"; }, 2200);
});
