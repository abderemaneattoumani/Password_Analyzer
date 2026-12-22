import { cadenas } from './cadenas.js';
import { charger, analyser, candidats, conseils, entropie, duree, fuites, phrase, code, ATTAQUES, NIVEAUX } from './moteur.js';
import mots from './mots.js';

const $ = s => document.querySelector(s);
const el = (nom, texte, classe) => { const e = document.createElement(nom); if (texte) e.textContent = texte; if (classe) e.className = classe; return e; };
const nb = n => n.toLocaleString('fr-FR').replaceAll('\u202f', '\u00a0');
const champ = $('#mdp');
const TEINTES = ['#ff7a66', '#ffa06e', '#ffc878', '#c6baff', '#a5f0dc'];

const rouleaux = cadenas($('#cadenas'));
const EXEMPLE = 'devine-moi';

const modele = charger(new URL('../model/', import.meta.url));
modele.catch(() => { $('#temps').textContent = 'Le modèle n’a pas pu être chargé.'; $('#note').textContent = 'Vérifiez votre connexion, puis rechargez la page.'; });
modele.then(m => {
  const pc = x => (x * 100).toLocaleString('fr-FR', { maximumFractionDigits: 0 }) + ' %';
  const v = { entrainement: nb(m.mk.entrainement), test: nb(m.mk.test), '1e10': pc(m.mk.casses['1e10']), exactitude: pc(m.cl.exactitude) };
  document.querySelectorAll('[data-m]').forEach(e => { e.textContent = v[e.dataset.m]; });
}).catch(() => {});

const CE_QUE = {
  dictionary: q => {
    if (q.dictionary_name === 'user_inputs') return `« ${q.token} » est un mot français courant.`;
    if (q.l33t) return `« ${q.token} » est lu comme « ${q.matched_word} ». Remplacer des lettres par des signes ne trompe plus personne.`;
    if (q.reversed) return `« ${q.token} » est un mot écrit à l’envers.`;
    if (q.dictionary_name === 'passwords') return `« ${q.token} » figure dans les listes de mots de passe courants.`;
    if (/names/.test(q.dictionary_name)) return `« ${q.token} » est un nom ou un prénom.`;
    return `« ${q.token} » est dans un dictionnaire.`;
  },
  spatial: q => `« ${q.token} » suit les touches du clavier.`,
  repeat: q => `« ${q.token} » répète le même motif.`,
  sequence: q => `« ${q.token} » est une suite logique.`,
  regex: q => `« ${q.token} » ressemble à une année.`,
  date: q => `« ${q.token} » ressemble à une date.`,
};

function raisons(r) {
  const l = [];
  if (r.rang) l.push([`C’est le mot de passe n° ${nb(r.rang)} de la fuite RockYou. Un attaquant l’essaie dès le début.`]);
  for (const q of r.sequence) if (q.token.length > 2 && CE_QUE[q.pattern]) l.push([CE_QUE[q.pattern](q)]);
  const faciles = r.lettres.filter(c => c.bits < 2).length;
  if (faciles) l.push([`L’IA a deviné ${faciles} caractère${faciles > 1 ? 's' : ''} sur ${r.longueur} presque à coup sûr.`]);
  if (r.longueur < 12) l.push([`${r.longueur} caractère${r.longueur > 1 ? 's' : ''}, c’est court. Visez 14 ou plus.`]);
  if (!l.length) l.push(['Aucun mot connu, aucune suite, aucune date.', 'bien']);
  if (r.longueur >= 14) l.push([`${r.longueur} caractères : la longueur est ce qui protège le mieux.`, 'bien']);
  return l;
}

const bits = log => { const b = entropie(log); return `${b < 10 ? b.toLocaleString('fr-FR', { maximumFractionDigits: 1 }) : Math.round(b)} bits`; };
function montrerEntropie(r) {
  const plein = 128, vrai = entropie(r.log), max = Math.max(r.theorique, vrai);
  $('#bits-vrais').textContent = bits(r.log); $('#bits-max').textContent = `${Math.round(max)} bits`;
  $('#jauge-vraie').style.setProperty('--p', Math.min(1, vrai / plein)); $('#jauge-max').style.setProperty('--p', Math.min(1, max / plein));
  $('#jauges').style.setProperty('--teinte', TEINTES[r.niveau]);
  $('#entropie-dit').textContent = max - vrai > 12 ? `Les calculateurs simples annoncent ${Math.round(max)} bits, parce qu’ils comptent seulement les types de caractères. Des habitudes prévisibles en font perdre ${Math.round(max - vrai)}.`
    : 'Les deux valeurs sont proches : rien de prévisible n’a été trouvé.';
}
/* Chaque gain est recalculé par le vrai moteur sur une version modifiée du mot de passe. */
async function montrerConseils(m, r, moi) {
  const c = conseils(r);
  $('#conseils').replaceChildren(...c.map(([x, k]) => el('li', x, k)));
  const g = $('#gains'); g.replaceChildren();
  if (r.niveau === 4) return;
  const idees = [['En ajoutant deux mots sans rapport', r.mdp + '-' + mots[1777 % mots.length] + '-' + mots[4242 % mots.length]], ['En ajoutant quatre caractères au hasard', r.mdp + 'k7&R']];
  const n = await Promise.all(idees.map(([, v]) => analyser(m, window.zxcvbn, v)));
  if (moi !== tour) return;
  const dl = el('dl');
  idees.forEach(([x], i) => { if (n[i].log <= r.log + 0.3) return; const d = el('div'); d.append(el('dt', x), el('dd', duree(n[i].log - ATTAQUES[0].log))); dl.append(d); });
  if (dl.childNodes.length) g.append(el('p', `Aujourd’hui, il tiendrait ${duree(r.log - ATTAQUES[0].log)}. L’analyse a refait le calcul :`), dl);
}

const repos = m => { if (!champ.value) { rouleaux.lisible(true); rouleaux.montrer(candidats(m, EXEMPLE), true); } };
modele.then(repos, () => {});

let dernier = null, tour = 0;
async function lancer() {
  const mdp = champ.value, moi = ++tour;
  document.body.classList.toggle('rempli', !!mdp);
  $('#detail').hidden = !mdp;
  $('#fuites-res').textContent = '';
  if (!mdp) { dernier = null; modele.then(repos, () => {}); $('#temps').textContent = $('#note').textContent = ''; $('#classeur').textContent = 'Tapez un mot de passe pour voir son avis.'; return; }
  let r, m;
  try { m = await modele; r = await analyser(m, window.zxcvbn, mdp); } catch { return; }
  if (moi !== tour) return;
  dernier = r;
  const t = $('#temps'), b = el('b', duree(r.log - ATTAQUES[0].log));
  t.style.setProperty('--teinte', TEINTES[r.niveau]);
  t.replaceChildren('Il tiendrait ', b, '.');
  $('#note').replaceChildren(el('strong', NIVEAUX[r.niveau]), `, si le fichier volé est mal protégé. Entropie : ${bits(r.log)}.`);
  montrerEntropie(r); montrerConseils(m, r, moi);
  rouleaux.montrer(candidats(m, mdp)); rouleaux.lisible(champ.type === 'text');
  $('#raisons').replaceChildren(...raisons(r).map(([x, c]) => el('li', x, c)));
  $('#pourquoi-titre').textContent = r.niveau < 3 ? 'Ce qui le fait tomber' : 'Ce qui le fait tenir';
  $('#attaques').replaceChildren(...ATTAQUES.map(a => { const d = el('div'); d.append(el('dt', a.nom), el('dd', duree(r.log - a.log), 't'), el('dd', a.detail)); return d; }));
  const c = r.classe;
  $('#classeur').textContent = `Son avis sur le vôtre : « ${NIVEAUX[c.niveau]} », sûre à ${Math.round(c.confiance * 100)} %. ${c.niveau === r.niveau ? 'Même réponse que l’analyse complète.' : `L’analyse complète dit « ${NIVEAUX[r.niveau]} ».`}`;
}
champ.addEventListener('input', lancer);

function afficher(v) {
  champ.type = v ? 'text' : 'password';
  $('#voir').textContent = v ? 'Masquer' : 'Afficher'; $('#voir').setAttribute('aria-pressed', v);
  if (champ.value) rouleaux.lisible(v);
}
$('#voir').onclick = () => { afficher(champ.type === 'password'); champ.focus(); };
const essayer = mdp => { champ.value = mdp; afficher(true); lancer(); };
for (const m of ['Password123!', 'Soleil2024', 'xT7#qLz9vR&2']) { const b = el('button', m); b.type = 'button'; b.onclick = () => essayer(m); $('#exemples').append(b); }

$('#fuites').onclick = async e => {
  const res = $('#fuites-res'), b = e.currentTarget, mdp = champ.value;
  b.disabled = true; res.textContent = 'Recherche en cours.';
  try {
    const n = await fuites(mdp);
    if (champ.value === mdp) res.replaceChildren(...(n ? [el('strong', `Oui, ${nb(n)} fois.`), ' Ne l’utilisez plus, même s’il a l’air solide.'] : [el('strong', 'Non, il n’y figure pas.'), ' Cela ne prouve pas qu’il est solide.']));
  } catch { res.textContent = 'Le service ne répond pas. Réessayez dans un moment.'; }
  b.disabled = false;
};

$('#bilan').onclick = () => {
  const r = dernier; if (!r) return;
  const masque = x => x.replace(/« .*? »/g, 'Une partie');
  const t = ['Password Analyzer, bilan du ' + new Date().toLocaleString('fr-FR'), '', `Niveau : ${NIVEAUX[r.niveau]}`, `Longueur : ${r.longueur} caractères`, `Entropie mesurée : ${bits(r.log)}`, `Entropie si tout était au hasard : ${Math.round(r.theorique)} bits`, '', 'Temps pour le trouver',
    ...ATTAQUES.map(a => `- ${a.nom} : ${duree(r.log - a.log)}`), '', 'Remarques', ...raisons(r).map(([x]) => '- ' + masque(x)), '', 'Recommandations', ...conseils(r).map(([x, k]) => `${{ oui: '[ok]', non: '[à faire]', bravo: '[ok]' }[k] || '[info]'} ${x}`), '', 'Le mot de passe ne figure pas dans ce fichier.'].join('\n');
  const a = el('a'); a.href = URL.createObjectURL(new Blob(['\ufeff' + t], { type: 'text/plain' })); a.download = 'bilan-mot-de-passe.txt'; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

/* Fabrique */
const taille = $('#taille'), type = () => $('[name=type]:checked').value;
function tirer() {
  const n = +taille.value, p = type() === 'phrase', r = p ? phrase(mots, n) : code(n);
  $('#taille-nom').textContent = p ? `${n} mots` : `${n} caractères`;
  $('#nouveau').textContent = r.texte;
  $('#nouveau-force').textContent = `Même en sachant comment il est tiré, il faudrait ${duree(r.bits * Math.log10(2) - ATTAQUES[0].log)} pour essayer toutes les possibilités, à 10 milliards par seconde.`;
}
document.querySelectorAll('[name=type]').forEach(i => { i.onchange = () => { const p = type() === 'phrase'; taille.min = p ? 4 : 10; taille.max = p ? 9 : 32; taille.value = p ? 6 : 16; tirer(); }; });
taille.oninput = tirer; $('#refaire').onclick = tirer;
$('#copier').onclick = async e => { const b = e.currentTarget; try { await navigator.clipboard.writeText($('#nouveau').textContent); b.textContent = 'Copié'; } catch { b.textContent = 'Sélectionnez-le et copiez-le'; } setTimeout(() => { b.textContent = 'Copier'; }, 1800); };
$('#tester').onclick = () => { essayer($('#nouveau').textContent); $('#scene').scrollIntoView(); };
tirer();
