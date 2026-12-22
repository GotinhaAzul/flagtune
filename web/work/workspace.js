// The folder picker grants browser file capabilities. The index stores names
// and handles only; PDF bytes are read after an explicit open or mention.
import { tx } from '../app/i18n.js';
import { documentAlias } from '/work/chat.js';
import { kindOf, stripExtension } from '/work/kinds.js';

const MAX_ENTRIES = 2000;
const MAX_PDFS = 250;
const MAX_DEPTH = 8;
const documentKind = name => kindOf(name)?.kind || null;
const hidden = name => name.startsWith('.');

function finish(name, entries, limited) {
  const paths = [...entries].sort((a, b) =>
    a.relativePath.localeCompare(b.relativePath, 'en', { sensitivity: 'base' }) ||
    a.relativePath.localeCompare(b.relativePath, 'en'));
  const used = new Set();
  for (const entry of paths) {
    entry.alias = uniqueAlias(entry.name, used);
  }
  return { name, entries: paths, limited };
}

function uniqueAlias(fileName, used) {
  const base = documentAlias(stripExtension(fileName));
  let alias = base, suffix = 2;
  while (used.has(alias)) alias = `${base.slice(0, 44)}_${suffix++}`;
  used.add(alias);
  return alias;
}

// A file made in Work joins the index without renaming anyone else's alias.
export function addEntry(workspace, entry) {
  entry.alias = uniqueAlias(entry.name, new Set(workspace.entries.map(e => e.alias)));
  workspace.entries.push(entry);
  return entry;
}

export async function workspaceFromHandle(handle) {
  const entries = [];
  const folders = [{ directory: handle, prefix: '', depth: 0 }];
  let seen = 0, limited = false;
  while (folders.length && seen < MAX_ENTRIES && entries.length < MAX_PDFS) {
    const { directory, prefix, depth } = folders.shift();
    try {
      for await (const item of directory.values()) {
        if (++seen > MAX_ENTRIES || entries.length >= MAX_PDFS) { limited = true; break; }
        if (hidden(item.name)) continue;
        const relativePath = prefix + item.name;
        if (item.kind === 'directory') {
          if (depth < MAX_DEPTH) folders.push({ directory: item, prefix: relativePath + '/', depth: depth + 1 });
          else limited = true;
        } else if (item.kind === 'file' && documentKind(item.name)) {
          entries.push({ name: item.name, kind: documentKind(item.name), relativePath, handle: item, getFile: () => item.getFile() });
        }
      }
    } catch (error) {
      // A root denial should not unlock an empty Work session.
      if (depth === 0) throw error;
      limited = true;
    }
  }
  return { ...finish(handle.name, entries, limited || folders.length > 0), root: handle };
}

export function workspaceFromFiles(files) {
  if (!files.length) throw new Error(tx`Choose a folder that contains files.`);
  const name = files[0].webkitRelativePath.split('/')[0];
  if (!name || !files[0].webkitRelativePath.includes('/')) throw new Error(tx`This browser did not grant a folder.`);
  const entries = [];
  let limited = false;
  for (let i = 0; i < files.length; i++) {
    if (i >= MAX_ENTRIES || entries.length >= MAX_PDFS) { limited = true; break; }
    const file = files[i], [root, ...parts] = file.webkitRelativePath.split('/');
    if (root !== name || !parts.length || parts.some(hidden) || !documentKind(file.name)) continue;
    if (parts.length > MAX_DEPTH + 1) { limited = true; continue; }
    entries.push({ name: file.name, kind: documentKind(file.name), relativePath: parts.join('/'), handle: null, getFile: async () => file });
  }
  return finish(name, entries, limited);
}

// Loose files instead of a folder: phones and some browsers have no folder picker.
export function workspaceFromLooseFiles(files) {
  const entries = [], seen = new Set();
  for (const file of files.slice(0, MAX_PDFS)) {
    if (!documentKind(file.name) || seen.has(file.name)) continue;
    seen.add(file.name);
    entries.push({ name: file.name, kind: documentKind(file.name), relativePath: file.name, handle: null, getFile: async () => file });
  }
  if (!entries.length) throw new Error(tx`Work opens PDF, Word (.docx), Excel (.xlsx) and Flagtune design files.`);
  return finish(tx`Your files`, entries, files.length > MAX_PDFS);
}
