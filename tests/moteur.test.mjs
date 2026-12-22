import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { createRequire } from 'node:module';
import * as M from '../docs/js/moteur.js';
import mots from '../docs/js/mots.js';

const lire = n => readFileSync(new URL('../docs/model/' + n, import.meta.url));
const ab = b => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
const m = M.preparer({
  mk: JSON.parse(lire('markov.json')), cl: JSON.parse(lire('classeur.json')),
  markov: ab(gunzipSync(lire('markov.bin'))), classeur: ab(gunzipSync(lire('classeur.bin'))), rangs: ab(lire('rangs.bin')),
});
const zxcvbn = createRequire(import.meta.url)('../docs/vendor/zxcvbn.js');
const niveau = async p => (await M.analyser(m, zxcvbn, p)).niveau;

test('le classeur donne les mêmes réponses que scikit-learn', () => {
  const r = JSON.parse(readFileSync(new URL('classeur_reference.json', import.meta.url)));
  assert.deepEqual(r.x.map(x => M.classer(m, x).niveau), r.y);
});
test('les mots de passe courants sont très faibles ou faibles', async () => {
  for (const p of ['123456', 'password', 'motdepasse', 'soleil', 'azertyuiop', 'iloveyou12']) assert.equal(await niveau(p), 0, p);
  for (const p of ['Password123!', 'Azertyuiop1!', 'P@ssw0rd2024!', 'Marseille13!', 'Soleil2024!']) assert.ok(await niveau(p) <= 1, p);
});
test('les tirages au sort sont forts', async () => {
  for (let i = 0; i < 30; i++) {
    assert.equal(await niveau(M.code(16).texte), 4);
    assert.ok(await niveau(M.phrase(mots, 6).texte) >= 3);
  }
});
test('rang exact dans la fuite', async () => {
  assert.equal((await M.analyser(m, zxcvbn, '123456')).rang, 1);
  assert.equal((await M.analyser(m, zxcvbn, 'kT9$vq!Lw2')).rang, undefined);
});
test('entrées inhabituelles', async () => {
  for (const p of ['é', '🙂🙂', '日本語', ' ', 'a'.repeat(500), '\u0301', '<img src=x>']) { const r = await M.analyser(m, zxcvbn, p); assert.ok(Number.isFinite(r.log), p); }
});
test('durées lisibles', () => {
  assert.equal(M.duree(0), '1 seconde'); assert.equal(M.duree(Math.log10(86400 * 3)), '3 jours');
  assert.equal(M.duree(40), 'plus longtemps que l’âge de l’Univers');
});
test('tirage sans biais visible', () => { const c = Array(6).fill(0); for (let i = 0; i < 6e4; i++) c[M.hasard(6)]++; assert.ok(Math.max(...c) - Math.min(...c) < 700); });
test('empreinte SHA-1', async () => assert.equal(await M.empreinte('password'), '5BAA61E4C9B93F3F0682250B6CF8331B7EE68FD8'));

test('entropie : dix chiffres au hasard valent 33 bits, un mot connu presque rien', async () => {
  assert.ok(Math.abs(M.hasardParfait('8305917264') - 33.2) < 0.1);
  assert.ok(Math.abs(M.entropie(10) - 33.2) < 0.1);
  const r = await M.analyser(m, zxcvbn, 'P@ssw0rd123!');
  assert.ok(r.theorique > 75 && M.entropie(r.log) < 35);
});
test('recommandations : justes, vouvoyées, sans morceau du mot de passe', async () => {
  const c = async p => M.conseils(await M.analyser(m, zxcvbn, p));
  const fort = await c('xT7#qLz9vR&2mKp4');
  assert.deepEqual(fort.map(x => x[1]), ['oui', 'oui', 'oui', 'oui', 'oui', 'bravo']); assert.match(fort[0][0], /16 caractères/);
  for (const p of ['Password123!', 'Azertyuiop2024!!', 'soleil', 'Marseille-13-2019']) { const l = await c(p); assert.ok(l.some(x => x[1] === 'non'), p); assert.ok(!l.some(x => x[1] === 'bravo'), p); assert.ok(!l.some(x => /Password|Marseille|2019|soleil/.test(x[0]))); }
  assert.ok(!(await c(M.phrase(mots, 7).texte)).some(x => x[1] === 'non'));
});
