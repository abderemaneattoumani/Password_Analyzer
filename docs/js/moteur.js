/*
 * Moteur d'analyse. Tout se passe dans la page : aucune fonction de ce fichier n'envoie quoi que ce soit.
 *
 * Trois estimations du nombre d'essais nécessaires, et on garde toujours la plus sévère :
 *   1. rang exact dans les 50 000 premiers mots de passe de la fuite RockYou ;
 *   2. modèle appris sur 14 millions de mots de passe de cette fuite ;
 *   3. zxcvbn : dictionnaires, claviers, dates, substitutions (p@ssw0rd).
 */
const A = 96;

/* Mots français que zxcvbn, d'origine américaine, ne connaît pas. */
export const MOTS_FR = ('motdepasse mdp azerty azertyuiop qsdfghjklm wxcvbn bonjour salut soleil lune etoile chocolat doudou loulou ' +
  'cheval chien chat chaton maman papa famille amour amitie bisous coucou marseille paris lyon nantes bordeaux toulouse lille ' +
  'france francais football foot rugby musique guitare vacances ecole lycee college maison voiture secret ordinateur internet ' +
  'portable clavier souris bienvenue administrateur utilisateur invite printemps automne janvier fevrier mars avril juin juillet ' +
  'aout septembre octobre novembre decembre lundi mardi mercredi jeudi vendredi samedi dimanche princesse licorne papillon ' +
  'cacahuete nounours chouchou poussin biscuit fraise orange citron cerise nicolas julien camille thomas alexandre mohamed').split(' ');

async function octets(url, gzip) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} : ${r.status}`);
  if (!gzip) return r.arrayBuffer();
  return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

export async function charger(base) {
  const json = async n => (await fetch(new URL(n, base))).json();
  const [mk, markov, cl, classeur, rangs] = await Promise.all([
    json('markov.json'), octets(new URL('markov.bin', base), true),
    json('classeur.json'), octets(new URL('classeur.bin', base), true),
    octets(new URL('rangs.bin', base)),
  ]);
  return preparer({ mk, markov, cl, classeur, rangs });
}

export function preparer({ mk, markov, cl, classeur, rangs }) {
  const n = new DataView(markov).getUint32(0, true);
  const contextes = new Map(), ids = new Uint32Array(markov.slice(4, 4 + n * 4));
  ids.forEach((c, i) => contextes.set(c, i));
  const rang = new Map(), vue = new DataView(rangs);
  for (let i = 0; i < rangs.byteLength; i += 4) { const h = vue.getUint32(i); if (!rang.has(h)) rang.set(h, i / 4 + 1); }
  return {
    mk, cl, contextes, rang,
    t3: new Uint8Array(markov, 4 + n * 4, A ** 3), t4: new Uint8Array(markov, 4 + n * 4 + A ** 3),
    noeuds: new DataView(classeur),
  };
}

/* Bits de surprise de chaque caractère : 0 = évident pour l'IA, 7 et plus = imprévisible. */
export function surprises(m, mdp) {
  let p3 = 0, p2 = 0, p1 = 0, total = 0;
  const lettres = [];
  const lire = c => {
    const i = m.contextes.get((p3 * A + p2) * A + p1);
    return (i === undefined ? m.t3[(p2 * A + p1) * A + c] : m.t4[i * A + c]) / m.mk.echelle;
  };
  for (const car of mdp) {
    const simple = car.normalize('NFD')[0], code = simple.charCodeAt(0);
    const connu = simple.length === 1 && code >= 32 && code <= 126;
    const c = connu ? code - 31 : 0;
    // un accent double à peu près deux fois le choix ; un caractère hors ASCII est compté comme rare
    const bits = connu ? lire(c) + (simple === car ? 0 : 2) : 10;
    lettres.push({ car, bits });
    total += bits;
    p3 = p2; p2 = p1; p1 = c;
  }
  if (lettres.length) total += lire(0);
  return { lettres, total };
}

/* Pour chaque position, les 95 caractères dans l'ordre où l'IA les essaierait, et le rang de celui qui est tapé. */
export function candidats(m, mdp) {
  let p3 = 0, p2 = 0, p1 = 0;
  const { lettres } = surprises(m, mdp);
  return lettres.map(({ car, bits }) => {
    const i = m.contextes.get((p3 * A + p2) * A + p1), cout = c => (i === undefined ? m.t3[(p2 * A + p1) * A + c] : m.t4[i * A + c]);
    const ordre = Array.from({ length: 95 }, (_, k) => k + 1).sort((a, b) => cout(a) - cout(b)).map(c => String.fromCharCode(c + 31));
    let rang = ordre.indexOf(car);
    if (rang < 0) { ordre.push(car); rang = 95; }
    const simple = car.normalize('NFD')[0], code = simple.charCodeAt(0);
    p3 = p2; p2 = p1; p1 = simple.length === 1 && code >= 32 && code <= 126 ? code - 31 : 0;
    return { ordre, rang, bits };
  });
}

function essaisMarkov(m, bits) {
  const { x0, courbe } = m.mk, x = bits - x0;
  if (x <= 0) return courbe[0];
  const i = Math.floor(x);
  if (i >= courbe.length - 1) return courbe.at(-1) + (x - courbe.length + 1);
  return courbe[i] + (courbe[i + 1] - courbe[i]) * (x - i);
}

export function mesures(mdp) {
  const nb = r => (mdp.match(r) || []).length, oui = r => +r.test(mdp);
  return [
    [...mdp].length, nb(/\p{Ll}/gu), nb(/\p{Lu}/gu), nb(/\p{Nd}/gu), nb(/[^\p{L}\p{N}]/gu), new Set(mdp).size,
    oui(/012|123|234|345|456|567|678|789|890/),
    oui(/abc|bcd|cde|def|efg|fgh|ghi|hij|ijk|jkl|klm|lmn|mno|nop|opq|pqr|qrs|rst|stu|tuv|uvw|vwx|wxy|xyz/i),
    oui(/qwerty|azerty|qwert|asdf|zxcv|1q2w|pass|admin|login/i),
    +(new Set(mdp).size === 1), oui(/(19|20)\d{2}|[0-3]\d[0-1]\d\d{2}/),
    oui(/^\p{Lu}/u), oui(/\p{Nd}$/u), oui(/[^a-zA-Z0-9]$/),
  ];
}

/* Le Gradient Boosting d'origine : 750 arbres, cinq niveaux. Il ne voit que la forme du mot de passe. */
export function classer(m, x) {
  const scores = [...m.cl.depart], v = m.noeuds;
  m.cl.racines.forEach((racine, k) => {
    let i = racine;
    for (;;) {
      const f = v.getInt8(i * 8);
      if (f < 0) { scores[k % 5] += v.getFloat32(i * 8 + 4, true); return; }
      i = x[f] <= v.getUint8(i * 8 + 1) ? i + 1 : racine + v.getUint16(i * 8 + 2, true);
    }
  });
  const max = Math.max(...scores), e = scores.map(s => Math.exp(s - max)), t = e.reduce((a, b) => a + b);
  return { niveau: scores.indexOf(max), confiance: 1 / t };
}

async function rangFuite(m, mdp) {
  const h = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(mdp));
  return m.rang.get(new DataView(h).getUint32(0));
}

const BITS_MAX = Math.log2(95);

/* Seuils en log10 du nombre d'essais */
const SEUILS = [6, 10, 16, 20];
export const NIVEAUX = ['Très faible', 'Faible', 'Moyen', 'Fort', 'Très fort'];

export async function analyser(m, zxcvbn, mdp) {
  const s = surprises(m, mdp);
  // Essayer toutes les combinaisons reste toujours possible : l'IA ne peut pas annoncer plus que ça.
  const ia = Math.min(essaisMarkov(m, s.total), s.lettres.length * BITS_MAX) * Math.log10(2);
  const z = zxcvbn(mdp.slice(0, 72), MOTS_FR);
  // zxcvbn compte 10 essais par caractère qu'il ne reconnaît pas, même tiré au hasard.
  // Pour ces morceaux-là, à partir de 4 caractères, on prend le coût mesuré par l'IA s'il est plus élevé.
  const bits = [...mdp].flatMap((c, i) => Array.from({ length: c.length }, (_, k) => (k ? 0 : s.lettres[i].bits)));
  const reste = z.sequence.filter(q => q.pattern === 'bruteforce' && q.j - q.i >= 3)
    .reduce((t, q) => t + Math.max(0, bits.slice(q.i, q.j + 1).reduce((a, b) => a + Math.min(b, BITS_MAX), 0) * Math.log10(2) - q.guesses_log10), 0);
  const regles = Math.max(0, z.guesses_log10) + reste + Math.max(0, mdp.length - 72) * 0.3;
  const rang = await rangFuite(m, mdp);
  const avis = [{ qui: 'ia', log: ia }, { qui: 'regles', log: regles }];
  if (rang) avis.push({ qui: 'fuite', log: Math.log10(rang) });
  const pire = avis.reduce((a, b) => (b.log < a.log ? b : a));
  const niveau = SEUILS.filter(x => pire.log >= x).length;
  return { mdp, longueur: [...mdp].length, lettres: s.lettres, ia, regles, rang, log: pire.log, qui: pire.qui, niveau, theorique: hasardParfait(mdp), sequence: z.sequence, classe: classer(m, mesures(mdp)) };
}

/* Vitesses d'attaque, en essais par seconde */
export const ATTAQUES = [
  { nom: 'Fichier volé, mal protégé', detail: 'un site qui stockait des empreintes rapides (MD5, SHA-1) : 10 milliards d’essais par seconde', log: 10 },
  { nom: 'Fichier volé, bien protégé', detail: 'un site qui utilise bcrypt : 10 000 essais par seconde', log: 4 },
  { nom: 'Page de connexion', detail: 'un site qui bloque après trop d’erreurs : 100 essais par heure', log: Math.log10(100 / 3600) },
];

export function duree(logSec) {
  const s = 10 ** logSec, f = (n, un, pl = un + 's') => { const r = n < 10 ? Math.round(n) : Number(n.toPrecision(2)); return `${r.toLocaleString('fr-FR')} ${r > 1 ? pl : un}`; };
  if (s < 0.001) return 'moins d’une milliseconde';
  if (s < 1) return 'moins d’une seconde';
  if (s < 59.5) return f(s, 'seconde');
  if (s < 3570) return f(s / 60, 'minute');
  if (s < 85000) return f(s / 3600, 'heure');
  if (s < 2.6e6) return f(s / 86400, 'jour');
  if (s < 3.1e7) return f(s / 2.63e6, 'mois', 'mois');
  const a = s / 3.156e7;
  if (a < 1e6) return f(a, 'an');
  if (a < 1e9) return f(a / 1e6, 'million', 'millions') + ' d’années';
  if (a < 1.38e10) return f(a / 1e9, 'milliard', 'milliards') + ' d’années';
  return 'plus longtemps que l’âge de l’Univers';
}

/* Tirage sans biais, avec le générateur sécurisé du navigateur */
export function hasard(n) {
  const max = Math.floor(2 ** 32 / n) * n, t = new Uint32Array(1);
  do crypto.getRandomValues(t); while (t[0] >= max);
  return t[0] % n;
}
export function phrase(mots, n) {
  return { texte: Array.from({ length: n }, () => mots[hasard(mots.length)]).join('-'), bits: n * Math.log2(mots.length) };
}
const SIGNES = 'abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789!#$%&*+-=?@_';
export function code(n) {
  return { texte: Array.from({ length: n }, () => SIGNES[hasard(SIGNES.length)]).join(''), bits: n * Math.log2(SIGNES.length) };
}

/* Have I Been Pwned : seuls les 5 premiers caractères de l'empreinte SHA-1 partent, sur demande. */
export async function empreinte(mdp) {
  const h = new Uint8Array(await crypto.subtle.digest('SHA-1', new TextEncoder().encode(mdp)));
  return Array.from(h, o => o.toString(16).padStart(2, '0')).join('').toUpperCase();
}
export async function fuites(mdp) {
  const h = await empreinte(mdp);
  const r = await fetch('https://api.pwnedpasswords.com/range/' + h.slice(0, 5), { headers: { 'Add-Padding': 'true' }, referrerPolicy: 'no-referrer', credentials: 'omit' });
  if (!r.ok) throw new Error('réponse ' + r.status);
  const ligne = (await r.text()).split('\n').find(l => l.startsWith(h.slice(5)));
  return ligne ? parseInt(ligne.split(':')[1], 10) : 0;
}

/* Entropie : log2 du nombre d'essais. Un bit de plus double le travail. */
export const entropie = log => Math.max(0, log / Math.log10(2));
/* Ce qu'affichent les calculateurs simples : longueur × log2(taille de l'alphabet utilisé). */
export function hasardParfait(mdp) {
  const a = (/[a-z]/.test(mdp) ? 26 : 0) + (/[A-Z]/.test(mdp) ? 26 : 0) + (/[0-9]/.test(mdp) ? 10 : 0) + (/[!-/:-@[-`{-~ ]/.test(mdp) ? 33 : 0) + (/[^ -~]/.test(mdp) ? 100 : 0);
  return a ? [...mdp].length * Math.log2(a) : 0;
}
/* Recommandations : [texte, 'oui' | 'non' | 'info' | 'bravo']. Aucun morceau du mot de passe n'y figure. */
export function conseils(r) {
  const l = [], mdp = r.mdp, fort = r.niveau >= 3;
  l.push(r.longueur >= 14 ? [`Bonne longueur (${r.longueur} caractères)`, 'oui'] : [`Allongez-le : ${r.longueur} caractère${r.longueur > 1 ? 's' : ''}, visez au moins 14`, 'non']);
  for (const [re, oui, non] of [[/\p{Lu}/u, 'Majuscules présentes', 'Ajoutez une majuscule, ailleurs qu’au début'], [/\p{Ll}/u, 'Minuscules présentes', 'Ajoutez des minuscules'],
    [/\p{Nd}/u, 'Chiffres présents', 'Ajoutez des chiffres, ailleurs qu’à la fin'], [/[^\p{L}\p{N}]/u, 'Caractères spéciaux présents', 'Ajoutez un caractère spécial, au milieu']]) {
    if (re.test(mdp)) l.push([oui, 'oui']); else if (!fort) l.push([non, 'non']);
  }
  const vus = new Set(r.sequence.filter(q => q.token.length > 2).map(q => q.pattern));
  if (r.rang) l.push(['Abandonnez-le : il figure tel quel dans une fuite connue', 'non']);
  if (vus.has('dictionary')) l.push(fort ? ['Des mots connus, mais assez nombreux pour tenir', 'info'] : ['Remplacez les mots et les prénoms connus', 'non']);
  if (vus.has('spatial') || vus.has('sequence') || vus.has('repeat')) l.push([fort ? 'Une suite ou une répétition, compensée par le reste' : 'Évitez les suites et les répétitions (123, abc, azerty)', fort ? 'info' : 'non']);
  if (vus.has('date') || vus.has('regex')) l.push([fort ? 'Une date ou une année, compensée par le reste' : 'Retirez l’année ou la date', fort ? 'info' : 'non']);
  if (r.niveau === 4) l.push(['Excellent mot de passe. Gardez-le pour un seul site.', 'bravo']);
  else if (!l.some(([, k]) => k === 'non')) l.push([fort ? 'Bon mot de passe. Quelques caractères de plus le rendraient excellent.' : 'Tout semble coché, mais il reste devinable : ajoutez du vrai hasard', fort ? 'bravo' : 'non']);
  return l;
}
