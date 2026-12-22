/*
 * Un cadenas à rouleaux. Sur chaque rouleau, les 95 caractères possibles sont rangés dans l'ordre
 * où l'IA les essaierait, sachant les trois précédents. Le rouleau tourne jusqu'au tien :
 * un petit tour, elle l'avait deviné ; un long tour, elle a dû chercher.
 */
const calme = matchMedia('(prefers-reduced-motion: reduce)');
const VUES = 3; // lettres visibles au-dessus et au-dessous

export function cadenas(canvas) {
  const x = canvas.getContext('2d');
  let l = 0, h = 0, px = 1, rouleaux = [], clair = true, boucle = 0, essai = true;

  const teinte = t => (essai ? [183, 166, 255] : t < 2 ? [255, 122, 102] : t < 4.3 ? [255, 200, 120] : [183, 166, 255]);
  const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

  function peindre() {
    x.setTransform(px, 0, 0, px, 0, 0); x.clearRect(0, 0, l, h);
    if (!rouleaux.length) return;
    if (l < 60 || h < 60) return; // fenêtre cachée ou minuscule : rien à dessiner
    const marge = l < 500 ? 5 : 14, max = Math.floor((l - 2 * marge) / 18), vus = rouleaux.slice(-max), n = vus.length;
    const w = Math.min(84, (l - 2 * marge) / n), R = (h - 34) / 2, cy = R + 2, x0 = (l - w * n) / 2;

    // l'axe qui traverse le cadenas
    const axe = x.createLinearGradient(0, cy - 9, 0, cy + 9);
    axe.addColorStop(0, '#1b1838'); axe.addColorStop(0.35, '#6f68a8'); axe.addColorStop(1, '#141129');
    x.fillStyle = axe; x.fillRect(0, cy - 9, l, 18);

    vus.forEach((r, i) => {
      const gx = x0 + i * w, iw = w - Math.min(5, w * 0.12), c = teinte(r.bits);
      const g = x.createLinearGradient(0, cy - R, 0, cy + R);
      g.addColorStop(0, '#07060f'); g.addColorStop(0.2, '#1a1735'); g.addColorStop(0.5, '#3a3569'); g.addColorStop(0.8, '#171430'); g.addColorStop(1, '#05040b');
      x.fillStyle = g; x.beginPath(); x.roundRect(gx, cy - R, iw, R * 2, Math.min(9, w * 0.14)); x.fill();
      const bord = x.createLinearGradient(gx, 0, gx + iw, 0);
      bord.addColorStop(0, 'rgba(255,255,255,.13)'); bord.addColorStop(0.12, 'rgba(255,255,255,0)'); bord.addColorStop(0.88, 'rgba(0,0,0,0)'); bord.addColorStop(1, 'rgba(0,0,0,.45)');
      x.fillStyle = bord; x.fill();

      // la fenêtre du milieu
      const demi = R * 0.25;
      x.fillStyle = rgba(c, 0.17); x.fillRect(gx, cy - demi, iw, demi * 2);
      x.fillStyle = rgba(c, 0.95); x.fillRect(gx, cy - demi, iw, 2); x.fillRect(gx, cy + demi - 2, iw, 2);

      const base = Math.round(r.pos), corps = Math.min(w * 0.62, R * 0.36);
      x.textAlign = 'center'; x.textBaseline = 'middle';
      for (let k = base - VUES; k <= base + VUES; k++) {
        const a = (k - r.pos) * 0.44;
        if (Math.abs(a) > 1.45) continue;
        const e = Math.cos(a), au = Math.abs(k - r.pos) < 0.5, s = clair ? r.ordre[k] : (k >= 0 && k < 95 ? '•' : undefined);
        if (s === undefined) continue;
        x.save(); x.translate(gx + iw / 2, cy + Math.sin(a) * R * 0.97); x.scale(1, Math.max(e, 0.05));
        x.fillStyle = au ? '#fff' : `rgba(196,190,236,${(0.62 * e * e).toFixed(3)})`;
        x.font = `${au ? 650 : 450} ${corps}px 'Mona Sans',sans-serif`;
        x.fillText(s === ' ' ? '␣' : s, 0, 1); x.restore();
      }
      if (!essai && clair && w >= 34) {
        x.fillStyle = rgba(c, 1); x.font = "560 13px 'Mona Sans',sans-serif";
        const rang = Math.round(r.pos) + 1;
        x.fillText(rang > 95 ? 'rare' : rang === 1 ? '1er' : `${rang}e`, gx + iw / 2, h - 14);
      }
    });
  }
  function lancer() {
    cancelAnimationFrame(boucle);
    if (calme.matches) { rouleaux.forEach(r => { r.pos = r.rang; r.v = 0; }); peindre(); return; }
    let avant = performance.now();
    boucle = requestAnimationFrame(function pas(t) {
      // par petits pas : la durée reste la même sur un téléphone lent
      const temps = Math.max(0, Math.min((t - avant) / 1000, 0.3)), pas_ = Math.ceil(temps / 0.012), dt = temps / (pas_ || 1); avant = t;
      let bouge = false;
      for (const r of rouleaux) {
        for (let k = 0; k < pas_; k++) { r.v += ((r.rang - r.pos) * 90 - r.v * 17) * dt; r.pos += r.v * dt; }
        if (Math.abs(r.rang - r.pos) + Math.abs(r.v) > 0.02) bouge = true; else { r.pos = r.rang; r.v = 0; }
      }
      peindre();
      if (bouge) boucle = requestAnimationFrame(pas);
    });
  }
  new ResizeObserver(() => {
    l = canvas.clientWidth; h = canvas.clientHeight; px = Math.min(devicePixelRatio || 1, 2);
    canvas.width = l * px; canvas.height = h * px; peindre();
  }).observe(canvas);
  document.fonts?.ready.then(peindre);
  return {
    /* `demo` : rien n'est tapé, le cadenas affiche un mot d'exemple sans le noter */
    montrer(lettres, demo = false) { essai = demo; rouleaux = lettres.map((c, i) => ({ pos: 0, v: 0, ...rouleaux[i], ...c })); lancer(); },
    lisible(v) { clair = v; peindre(); },
  };
}
