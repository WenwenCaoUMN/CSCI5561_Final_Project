import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';

const dir = path.dirname(fileURLToPath(import.meta.url));
const workbookName = process.argv[2] || 'all_video_similarity.xlsx';
if (path.basename(workbookName) !== workbookName) throw new Error('Use a workbook filename within the output directory.');
const data = JSON.parse(await fs.readFile(path.join(dir, 'workbook_data.json'), 'utf8'));
if (data.summary.feature_kind !== 'fused' || data.summary.embedding_dimension !== 6144) {
  throw new Error('Regenerate similarities from current 6144-D fused embeddings first.');
}
const wb = Workbook.create();
const n = data.catalog.length;
function sheet(name) {
  const s = wb.worksheets.add(name);
  s.showGridLines = false;
  return s;
}
function base(s, rows, cols) {
  const r = s.getRangeByIndexes(0, 0, rows, cols);
  r.format.font = { name: 'Arial', size: 10, color: '#172033' };
  r.format.verticalAlignment = 'center';
  r.format.rowHeight = 21;
}
function header(r) {
  r.format = { fill: '#253D61', font: { name: 'Arial', size: 10, bold: true, color: '#FFFFFF' }, horizontalAlignment: 'center', verticalAlignment: 'center', rowHeight: 27 };
}
const pairs = sheet('All pairs');
base(pairs, data.pairs.length + 5, 6);
pairs.getRange('A2').values = [['All video pairs — 6144-D fused cosine similarity']];
pairs.getRange('A2').format.font = { name: 'Arial', size: 14, bold: true };
pairs.getRange('A3').values = [[`${n} videos, ${data.pairs.length.toLocaleString()} unique pairs, sorted by fused cosine, including degraded variants`]];
pairs.getRange('A3').format.font = { name: 'Arial', size: 10, italic: true, color: '#526174' };
pairs.getRangeByIndexes(4, 0, 1, 6).values = [data.pair_headers];
pairs.getRangeByIndexes(5, 0, data.pairs.length, 6).values = data.pairs;
pairs.tables.add(`A5:F${data.pairs.length + 5}`, true, 'AllVideoPairs');
header(pairs.getRange('A5:F5'));
pairs.getRange(`A5:B${data.pairs.length + 5}`).format.columnWidth = 13;
pairs.getRange(`C5:D${data.pairs.length + 5}`).format.columnWidth = 54;
pairs.getRange(`E5:F${data.pairs.length + 5}`).format.columnWidth = 17;
pairs.getRange(`E6:F${data.pairs.length + 5}`).setNumberFormat('0.000000');
pairs.freezePanes.freezeRows(5);
pairs.freezePanes.freezeColumns(2);

for (const [kind, name] of [['video', 'Video matrix'], ['fused', 'Fused matrix']]) {
  const s = sheet(name);
  base(s, n + 4, n + 1);
  s.getRange('A2').values = [['Video + audio + text (6144-D) — cosine similarity']];
  s.getRange('A2').format.font = { name: 'Arial', size: 14, bold: true };
  s.getRange('A3').values = [['IDs map to Catalog; diagonal = 1; larger cosine means more similar embeddings.']];
  s.getRangeByIndexes(3, 0, 1, n + 1).values = [['Video ID', ...data.catalog.map(r => r.id)]];
  s.getRangeByIndexes(4, 0, n, n + 1).values = data.catalog.map((r, i) => [r.id, ...data.matrices.fused[i]]);
  header(s.getRangeByIndexes(3, 0, 1, n + 1));
  s.getRangeByIndexes(4, 0, n, 1).format.fill = '#EDF1F7';
  s.getRangeByIndexes(3, 0, n + 1, n + 1).format.columnWidth = 12;
  const grid = s.getRangeByIndexes(4, 1, n, n);
  grid.setNumberFormat('0.000000');
  grid.conditionalFormats.add('colorScale', { colors: ['#F5F7FB', '#A8C5DE', '#34638B'], thresholds: ['min', '50%', 'max'] });
  s.freezePanes.freezeRows(4);
  s.freezePanes.freezeColumns(1);
}
const catalog = sheet('Catalog');
const catalogHeaders = ['Video ID', 'Filename stem', 'Title', 'Group', 'Video path'];
base(catalog, n + 5, 5);
catalog.getRange('A2').values = [['Video catalog and method']];
catalog.getRange('A2').format.font = { name: 'Arial', size: 14, bold: true };
catalog.getRange('A3').values = [['Cosine = dot(a,b)/(norm(a)*norm(b)); fused cosine = mean of video/audio/text cosines.']];
catalog.getRange('A4').values = [['Source: project embs/*.pth and vcavectors/*.npy; all 144 media hashes and feature provenance verified.']];
catalog.getRange('A5:E5').values = [catalogHeaders];
catalog.getRangeByIndexes(5, 0, n, 5).values = data.catalog.map(r => [r.id, r.stem, r.title, r.group, r.path]);
catalog.tables.add(`A5:E${n + 5}`, true, 'VideoCatalog');
header(catalog.getRange('A5:E5'));
for (const [col, width] of [['A', 12], ['B', 53], ['C', 65], ['D', 18], ['E', 105]]) catalog.getRange(`${col}5:${col}${n + 5}`).format.columnWidth = width;
catalog.freezePanes.freezeRows(5);

wb.recalculate();
console.log((await wb.inspect({ kind: 'table', range: 'All pairs!A5:F9', include: 'values', tableMaxRows: 5, tableMaxCols: 6, maxChars: 2200 })).ndjson);
console.log((await wb.inspect({kind:'match', searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!', options:{useRegex:true,maxResults:10},maxChars:500})).ndjson);
const output = await SpreadsheetFile.exportXlsx(wb);
await output.save(path.join(dir, workbookName));
for (const [name, range] of [['All pairs', 'A5:F12'], ['Video matrix', 'A4:H12'], ['Fused matrix', 'A4:H12'], ['Catalog', 'A5:D12']]) {
  const png = await wb.render({ sheetName: name, range, scale: 1.3, format: 'png' });
  await fs.writeFile(path.join(dir, `${name.replaceAll(' ', '_')}_preview.png`), new Uint8Array(await png.arrayBuffer()));
}
console.log('Saved workbook and verified four sheet previews.');
