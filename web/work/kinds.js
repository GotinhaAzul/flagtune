// The file kinds Work lists in a folder. Each kind keeps its own editor
// module; this table is only names, so listing a folder never loads them.

import { tx } from '../app/i18n.js';
export const KINDS = [
  { kind: 'design', ext: '.design.svg', label: tx`Design`, noun: tx`design`, icon: 'M12 3a9 9 0 1 0 0 18c1 0 1.5-.7 1.5-1.5 0-1.2-1-1.5-1-2.5s.8-1.5 2-1.5H17a4 4 0 0 0 4-4c0-4.4-4-8.5-9-8.5Z M7.5 11a1 1 0 1 0 .01 0 M10.5 7a1 1 0 1 0 .01 0 M15 7.5a1 1 0 1 0 .01 0' },
  { kind: 'pdf', ext: '.pdf', label: 'PDF', noun: 'PDF', icon: 'M6 3h8l4 4v14H6Z M14 3v4h4 M9 13h6 M9 17h4' },
  { kind: 'doc', ext: '.docx', label: tx`Document`, noun: tx`document`, icon: 'M6 3h8l4 4v14H6Z M14 3v4h4 M9 12h6 M9 15h6 M9 18h4' },
  { kind: 'sheet', ext: '.xlsx', label: tx`Spreadsheet`, noun: tx`workbook`, icon: 'M4 4h16v16H4Z M4 10h16 M4 15h16 M10 4v16' },
];

export function kindOf(name) {
  const lower = name.toLowerCase();
  return KINDS.find(k => lower.endsWith(k.ext)) || null;
}

export function stripExtension(name) {
  const kind = kindOf(name);
  return kind ? name.slice(0, -kind.ext.length) : name;
}

export function kindInfo(kind) {
  return KINDS.find(k => k.kind === kind);
}

export function registerKind(info) {
  if (!KINDS.some(k => k.kind === info.kind)) KINDS.push(info);
}
