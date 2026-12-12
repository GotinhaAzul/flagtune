"use strict";
/* lively-ui sprites: 12x12 pixel characters as inline SVG (crisp, cached, blinkable).
   a/b/c = the persona colour (base, 32% darker, 38% lighter); k = eyes (blink to the lid colour);
   other letters are fixed colours; "." is empty. Add your own: 12 rows of 12 characters. */
const SPRITES = {
  sprout: [
    "............",
    ".cc......cc.",
    "caac....caac",
    "caaab..baaac",
    ".bbaab.aabb.",
    "....bbbb....",
    ".....bb.....",
    "..oooooooo..",
    "..okooooko..",
    "..opooooop..",
    "...nooooon..",
    "....nnnnn...",
  ],
  tiel: [
    "....aa......",
    "...ac.......",
    "...ca.......",
    "..caaa......",
    ".caaaaa.....",
    ".akaaaag....",
    ".aoaayggg...",
    "..aaaygggg..",
    "...gggggGgg.",
    "...ggGgGGGg.",
    "....gggGG.G.",
    "....y..y....",
  ],
  bolt: [
    "......ccc...",
    ".....caab...",
    "....caab....",
    "...caab.....",
    "..caaaaaaa..",
    "..akaaakab..",
    "...bbaaab...",
    ".....aab....",
    "....aab.....",
    "...aab......",
    "...ab.......",
    "............",
  ],
  swift: [
    "............",
    "c..........c",
    "ac........ca",
    ".ac......ca.",
    ".aac....caa.",
    "..aacwwcaa..",
    "...aakwkaa..",
    "....bwwb....",
    ".....yy.....",
    ".....bb.....",
    "....b..b....",
    "............",
  ],
  lens: [
    "...cccc.....",
    "..caaaac....",
    ".caw..wac...",
    ".aw.kk.wa...",
    ".a..kk..a...",
    ".ba....ab...",
    "..baaaab....",
    "...bbbbGG...",
    ".......GGG..",
    "........GGG.",
    ".........GG.",
    "............",
  ],
  palette: [
    "............",
    "...wwwwww...",
    "..wwwwwwwww.",
    ".wrrwwyywwww",
    ".wrrwwyywwww",
    ".wwwwwwww...",
    ".wllwwww....",
    ".wllwwww....",
    ".wwwwwwwww..",
    "..wwaawwwwww",
    "...wwaawwww.",
    "....wwwwww..",
  ],
  owl: [
    "..b......b..",
    "..ab....ba..",
    "..aaaaaaaa..",
    ".awwaaaawwa.",
    ".awkwaawkwa.",
    ".aawwyywwaa.",
    ".aaaayyaaaa.",
    ".acaccaccab.",
    ".aacaccacab.",
    "..aaaaaaab..",
    "...y....y...",
    "............",
  ],
  robot: [
    ".....rr.....",
    ".....GG.....",
    "..gggggggg..",
    ".gccccccccg.",
    ".gcakccakcg.",
    ".gccccccccg.",
    ".gcabbbbacg.",
    "..gggggggg..",
    "...gGaaGg...",
    "..ggGaaGgg..",
    "..g.gggg.g..",
    "....g..g....",
  ],
  mushroom: [
    "............",
    "....aaaa....",
    "..aawaaaaa..",
    ".awwaaaawwa.",
    ".aaaaawaaaa.",
    "aawaaaaaaaba",
    "bbbbbbbbbbbb",
    "...wwwwww...",
    "...wkwwkw...",
    "...wwppww...",
    "...wwwwww...",
    "....wwww....",
  ],
  ghost: [
    "............",
    "....cccc....",
    "...caaaac...",
    "..caaaaaac..",
    "..akkaakka..",
    "..akkaakka..",
    "..aaaaaaaa..",
    "..aaabbaaa..",
    "..aaaaaaaa..",
    "..aaaaaaaa..",
    "..ab.ba.ba..",
    "..b...b..b..",
  ],
  octo: [
    "............",
    "....cccc....",
    "...caaaac...",
    "..caaaaaab..",
    "..akaaakab..",
    "..aaappaab..",
    "..aaaaaabb..",
    ".abababbaba.",
    ".a.a.a.b.b.b",
    "a..a..a..b..",
    "...a.....b..",
    "............",
  ],
  crystal: [
    ".....c......",
    "....cac.....",
    "...cwaab....",
    "..cwaaabb...",
    ".cwaaaaabb..",
    ".caakaakab..",
    ".caaaaaaab..",
    "..caaaaab...",
    "...caaab....",
    "....cab.....",
    ".....b......",
    "............",
  ],
  frog: [
    "............",
    "..ww....ww..",
    ".wkkw..wkkw.",
    ".wkkwaawkkw.",
    ".aaaaaaaaaa.",
    "aaaaaaaaaaaa",
    "aabbbbbbbbaa",
    ".aaaaaaaaaa.",
    ".accaaaacca.",
    "aab.aaaa.baa",
    "bb........bb",
    "............",
  ],
  cloud: [
    "............",
    "............",
    "....cccc....",
    "...caaaac...",
    ".cccaaaaacc.",
    "caaaaaaaaaac",
    "aaakaaaakaab",
    "aaaaabbaaaab",
    "aaaaaaaaaaab",
    ".bbbbbbbbbb.",
    "............",
    "............",
  ],
  // flagtune's mascot: a little radio with a screen face and a tuning dial
  radio: [
    "........y...",
    ".......G....",
    "......G.....",
    ".cccccccccc.",
    "caaaaaaaaaab",
    "awwwwwwaGaab",
    "awkwwkwaaaab",
    "awwwwwwaGaab",
    "aaaaaaaaaaab",
    "aGGyGGGGGGab",
    ".bbbbbbbbbb.",
    ".b........b.",
  ],
};
const SPRITE_FIXED = { w: "#f4f1ea", k: "#14161f", o: "#f08a3c", y: "#ffcf4a", r: "#ef5b5b", g: "#a7afbf", G: "#6b7387",
                       p: "#ff9fbd", l: "#79c9ff", n: "#9a6440" };
/** Persona colours that sit well on the ink background. */
const SPRITE_COLORS = ["#e8925a", "#ef6f5e", "#ff7aa8", "#c08cff", "#7aa7ff", "#4fb3e8", "#4fc7c0", "#6cc070", "#f2c14e", "#d8d2c4"];

function mixHex(hex, to, t) {
  const n = parseInt(hex.slice(1), 16), m = parseInt(to.slice(1), 16);
  const ch = s => Math.round(((n >> s) & 255) * (1 - t) + ((m >> s) & 255) * t);
  return "#" + ((1 << 24) | (ch(16) << 16) | (ch(8) << 8) | ch(0)).toString(16).slice(1);
}
const spriteCache = new Map();
/** spriteSvg({sprite, color}, "ps-live") -> inline SVG. Classes: ps-live (bob + blink), ps-xl (blink only). */
function spriteSvg(p, cls = "") {
  p = p || {};
  const name = SPRITES[p.sprite] ? p.sprite : "robot", color = /^#[0-9a-f]{6}$/i.test(p.color || "") ? p.color : "#e8925a";
  const key = name + color;
  let inner = spriteCache.get(key);
  if (!inner) {
    const pal = { a: color, b: mixHex(color, "#000000", .32), c: mixHex(color, "#ffffff", .38), ...SPRITE_FIXED };
    const runs = {};
    SPRITES[name].forEach((row, y) => {
      for (let x = 0; x < row.length;) {
        const ch = row[x]; let n = 1;
        while (row[x + n] === ch) n++;
        if (ch !== ".") (runs[ch] ||= []).push(`M${x} ${y}h${n}v1h-${n}z`);
        x += n;
      }
    });
    const lid = SPRITES[name].join("").match(/[a-z](?=k)/i)?.[0] || "a"; // shown while the eyes blink
    inner = Object.entries(runs).map(([ch, d]) => (ch === "k" ? `<path fill="${pal[lid]}" d="${d.join("")}"/><path class="eye"` : "<path") + ` fill="${pal[ch]}" d="${d.join("")}"/>`).join("");
    spriteCache.set(key, inner);
  }
  return `<svg class="ps ${cls}" viewBox="0 0 12 12" shape-rendering="crispEdges" aria-hidden="true">${inner}</svg>`;
}

/** Pixel icons for the few controls with personality. Use with class "pxi" (fill: currentColor). */
const PXI = {
  send: '<svg class="pxi" viewBox="0 0 12 12" shape-rendering="crispEdges"><path d="M5 1h2v1h1v1h1v1h1v2h-2v-1h-1v6h-2v-6h-1v1h-2v-2h1v-1h1v-1h1z"/></svg>',
  stop: '<svg class="pxi" viewBox="0 0 12 12" shape-rendering="crispEdges"><path d="M3 3h6v6h-6z"/></svg>',
  // a tent: lit half, shaded half, glowing door (animate .d with steps(2) while working)
  tent: '<svg viewBox="0 0 7 4" width="21" height="12" shape-rendering="crispEdges" aria-hidden="true"><path fill="#e39a52" d="M3 0h1v1H3zM2 1h2v1H2zM1 2h2v1H1zM0 3h3v1H0z"/><path fill="#b8673a" d="M4 1h1v1H4zM4 2h2v1H4zM4 3h3v1H4z"/><path class="d" fill="#ffd9a0" d="M3 2h1v2H3z"/></svg>',
};

/** "Afternoon Sam, what are we making?" */
function greeting(owner, line = "what are we making?") {
  const h = new Date().getHours();
  const part = h < 5 ? "Late night" : h < 12 ? "Morning" : h < 18 ? "Afternoon" : "Evening";
  return `${part}${owner ? " " + owner : ""}, ${line.replace(/^\w/, c => c.toLowerCase())}`;
}
