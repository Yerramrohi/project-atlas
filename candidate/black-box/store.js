/**
 * PROJECT ATLAS — Persistent Engineering Black Box Store (Level 2)
 *
 * Persists structured shift-handover entries in `candidate/black-box/handover.json`
 * so any fresh AI chat, teammate, or validator run immediately sees verified facts,
 * debunked/outdated claims with citations, and actionable next steps.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const HANDOVER_JSON_PATH = path.join(__dirname, 'handover.json');

function loadData() {
  if (!fs.existsSync(HANDOVER_JSON_PATH)) {
    return {
      schemaVersion: '1.0.0',
      workcell: 'ATLAS-6R Cell 04',
      verifiedFacts: [],
      outdatedOrFalseClaims: [],
      keyFiles: [],
      nextActions: [],
    };
  }
  return JSON.parse(fs.readFileSync(HANDOVER_JSON_PATH, 'utf8'));
}

function saveData(data) {
  data.updatedAt = new Date().toISOString();
  fs.writeFileSync(HANDOVER_JSON_PATH, `${JSON.stringify(data, null, 2)}\n`, 'utf8');
}

export const BLACK_BOX_STATUS = {
  implemented: true,
  storagePath: 'candidate/black-box/handover.json',
  message: 'Persistent Black Box handover active (verified vs outdated/false claims with citations).',
};

/**
 * Save or update a contextual engineering record in the persistent JSON store.
 * @param {{ category?: 'verified' | 'outdated', id?: string, topic?: string, claim?: string, fact?: string, status?: string, citations?: string[] }} entry
 */
export async function saveEntry(entry) {
  if (!entry || typeof entry !== 'object') {
    return { ok: false, implemented: true, message: 'saveEntry expects an entry object.' };
  }
  const data = loadData();
  if (entry.category === 'outdated' || entry.status) {
    const record = {
      id: entry.id || `FC-${data.outdatedOrFalseClaims.length + 1}`,
      status: entry.status || 'OUTDATED',
      claim: entry.claim || '',
      source: entry.source || 'candidate',
      whyFalse: entry.whyFalse || entry.fact || '',
      citations: Array.isArray(entry.citations) ? entry.citations : [],
    };
    data.outdatedOrFalseClaims.push(record);
    saveData(data);
    return { ok: true, implemented: true, entry: record };
  }

  const record = {
    id: entry.id || `VF-${data.verifiedFacts.length + 1}`,
    topic: entry.topic || 'Engineering note',
    fact: entry.fact || entry.claim || '',
    citations: Array.isArray(entry.citations) ? entry.citations : [],
  };
  data.verifiedFacts.push(record);
  saveData(data);
  return { ok: true, implemented: true, entry: record };
}

/**
 * List all persisted verified and outdated/contradicted entries.
 */
export async function listEntries() {
  const data = loadData();
  const entries = [
    ...(data.verifiedFacts || []).map((v) => ({ category: 'verified', ...v })),
    ...(data.outdatedOrFalseClaims || []).map((c) => ({ category: 'outdated_or_false', ...c })),
  ];
  return {
    ok: true,
    implemented: true,
    count: entries.length,
    entries,
  };
}

/**
 * Query relevant entries by keyword, file path, status, or citation.
 * @param {{ keyword?: string, category?: string }} [query]
 */
export async function queryEntries(query = {}) {
  const { entries } = await listEntries();
  const kw = typeof query.keyword === 'string' ? query.keyword.trim().toLowerCase() : '';
  const cat = typeof query.category === 'string' ? query.category.trim().toLowerCase() : '';

  const filtered = entries.filter((e) => {
    if (cat && !String(e.category).toLowerCase().includes(cat)) return false;
    if (!kw) return true;
    return JSON.stringify(e).toLowerCase().includes(kw);
  });

  return { ok: true, implemented: true, entries: filtered };
}

/**
 * Export a structured shift-handover summary for a fresh engineering or AI chat session.
 */
export async function exportHandover() {
  const data = loadData();
  return {
    ok: true,
    implemented: true,
    workcell: data.workcell,
    updatedAt: data.updatedAt,
    summary: data.summary,
    verifiedFacts: data.verifiedFacts,
    outdatedOrFalseClaims: data.outdatedOrFalseClaims,
    keyFiles: data.keyFiles,
    nextActions: data.nextActions,
  };
}
