// node tests/work_formula.mjs — Work's spreadsheet formula engine.
import assert from 'node:assert/strict';
import { address, calculator, parseFormula, shownFormula, storedFormula } from '../web/work/formula.js';

function sheetOf(name, cells, book) {
  const rows = new Map();
  for (const [ref, value] of Object.entries(cells)) {
    const p = address(ref);
    if (!rows.has(p.row)) rows.set(p.row, new Map());
    rows.get(p.row).set(p.col, { value: typeof value === 'string' && value.startsWith('=') ? { formula: value.slice(1) } : value });
  }
  return { name, workbook: book, findRow: r => rows.has(r) ? { findCell: c => rows.get(r).get(c) } : undefined };
}
const book = { worksheets: [] };
const main = sheetOf('Budget', {
  A1: 'Item', B1: 'Q1', C1: 'Q2', D1: 'Region',
  A2: 'Rent', B2: 1200, C2: 1250, D2: 'North',
  A3: 'Food', B3: 400, C3: 420, D3: 'South',
  A4: 'Fun', B4: 150.5, C4: 99, D4: 'North',
  F1: '=SUM(B2:B4)', F2: '=IF(F1>1700,"over","ok")', F3: '=ROUND(AVERAGE(B2:C4),1)', F4: '=VLOOKUP("food",A2:C4,3,FALSE)',
  F5: '=SUMIF(D2:D4,"North",B2:B4)', F6: '=COUNTIF(B2:B4,">300")', F7: '=A2&" costs "&B2', F8: '=XLOOKUP("Fun",A2:A4,C2:C4,"none")',
  F9: '=IFERROR(1/0,"n/a")', F10: '=Rates!B1*B2', F11: "='Rates'!B2+1", F12: '=INDEX(A2:C4,MATCH("Fun",A2:A4,0),2)',
  F13: '=UPPER(LEFT(A3,2))&LEN(A4)', F14: '=AND(B2>1000,C2<2000)', F15: '=1/0', F16: '=F15+1', F17: '=MAX(B2:C4)-MIN(B2:C4)',
  F18: '=COUNTA(A1:D4)', F19: '=TEXTJOIN(", ",TRUE,A2:A4)', F20: '=SUMPRODUCT(B2:B4,C2:C4)', F21: '=XLOOKUP("x",A2:A4,B2:B4)',
  F22: '=F23', F23: '=F22', F24: '=MOD(-7,3)', F25: '=10%*B2', F26: '=IFS(B3>500,"big",B3>300,"mid",TRUE,"small")',
}, book);
const rates = sheetOf('Rates', { A1: 'Tax', B1: 0.1, B2: '=Budget!B3/4' }, book);
book.worksheets.push(main, rates);
const calc = calculator(main);
const v = ref => calc.cell(address(ref));
assert.equal(v('F1'), 1750.5);
assert.equal(v('F2'), 'over');
assert.equal(v('F3'), 586.6);
assert.equal(v('F4'), 420);
assert.equal(v('F5'), 1350.5);
assert.equal(v('F6'), 2);
assert.equal(v('F7'), 'Rent costs 1200');
assert.equal(v('F8'), 99);
assert.equal(v('F9'), 'n/a');
assert.equal(v('F10'), 120);
assert.equal(v('F11'), 101);
assert.equal(v('F12'), 150.5);
assert.equal(v('F13'), 'FO3');
assert.equal(v('F14'), true);
assert.deepEqual(v('F15'), { error: '#DIV/0!' });
assert.deepEqual(v('F16'), { error: '#DIV/0!' });
assert.equal(v('F17'), 1250 - 99);
assert.equal(v('F18'), 16);
assert.equal(v('F19'), 'Rent, Food, Fun');
assert.equal(v('F20'), 1200 * 1250 + 400 * 420 + 150.5 * 99);
assert.deepEqual(v('F21'), { error: '#N/A' });
assert.deepEqual(v('F22'), { error: '#REF!' });
assert.equal(v('F24'), 2);
assert.equal(v('F25'), 120);
assert.equal(v('F26'), 'mid');
assert.equal(calc.preview('SUM(C2:C4)'), 1769);
// Newer functions are stored the way Excel expects and shown without the prefix.
assert.equal(storedFormula('XLOOKUP(A1,B:B,C:C)&CONCAT(A1)'), '_xlfn.XLOOKUP(A1,B:B,C:C)&_xlfn.CONCAT(A1)');
assert.equal(shownFormula('_xlfn.XLOOKUP(A1)'), 'XLOOKUP(A1)');
assert.equal(calc.preview('_xlfn.CONCAT("a",1)'), 'a1');
// Unknown or unsafe syntax is refused, never executed.
for (const bad of ['FOO(1)', 'A1:', 'SUM(A1', 'alert(1)', '1+', 'A1 B1', '`x`', 'INDIRECT("A1")']) assert.throws(() => parseFormula(bad), bad);
console.log('Work formulas passed: 26 cases across logic, text, lookups, conditional aggregates, cross-sheet refs, errors and cycles.');
{
  const c = calculator(main);
  assert.equal(c.preview('SUMPRODUCT((A2:A4="Rent")*(B2:B4+C2:C4))'), 2450);
  assert.equal(c.preview('SUMPRODUCT((D2:D4="North")*B2:B4)'), 1350.5);
  assert.equal(c.preview('SUM(B2:B4*2)'), 3501);
  assert.deepEqual(c.preview('B2:B4*2'), { error: '#VALUE!' });
  console.log('Work formulas passed: array arithmetic.');
}
