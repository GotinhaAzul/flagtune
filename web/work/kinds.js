// The file kinds Work lists in a folder. Each kind keeps its own editor
// module; this table is only names, so listing a folder never loads them.
export const KINDS = [
  { kind: 'pdf', ext: '.pdf', label: 'PDF', noun: 'PDF', icon: 'M6 3h8l4 4v14H6Z M14 3v4h4 M9 13h6 M9 17h4' },
  { kind: 'doc', ext: '.docx', label: 'Document', noun: 'document', icon: 'M6 3h8l4 4v14H6Z M14 3v4h4 M9 12h6 M9 15h6 M9 18h4' },
  { kind: 'sheet', ext: '.xlsx', label: 'Spreadsheet', noun: 'workbook', icon: 'M4 4h16v16H4Z M4 10h16 M4 15h16 M10 4v16' },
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
